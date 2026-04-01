"""
Baseline models for comparison under the current CommunityExpertCL protocol.

All baselines reuse the same task construction and evaluation pipeline so the
differences stay at the model/strategy level rather than the data protocol.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch_geometric.utils import softmax as pyg_softmax
from tqdm import tqdm

from models.prediction_model import ClassificationGCN


def _build_loss_mask(labels, train_idx, allowed_classes, device):
    """Build a boolean mask over train nodes restricted to allowed classes."""
    allowed = set(allowed_classes)
    mask = torch.zeros(labels.size(0), dtype=torch.bool, device=device)
    for idx in train_idx:
        if labels[idx].item() in allowed:
            mask[idx] = True
    return mask


def _clone_params(parameters):
    """Clone parameter tensors for later regularization."""
    return [p.detach().clone() for p in parameters]


def _distillation_loss(student_logits, teacher_logits, temperature):
    """Standard temperature-scaled distillation loss."""
    log_probs = F.log_softmax(student_logits / temperature, dim=1)
    targets = F.softmax(teacher_logits / temperature, dim=1)
    loss = -(targets * log_probs).sum(dim=1).mean()
    return loss * (temperature ** 2)


def _edge_attention_scores(hidden, edge_index):
    """
    A TWP-style edge saliency signal compatible with the current GCN backbone.

    This mirrors the original CGLB implementation idea: derive a normalized
    edge importance signal from hidden states, then use its norm to estimate
    parameter importance for topology-aware regularization.
    """
    src, dst = edge_index[0], edge_index[1]
    non_self = src != dst
    src = src[non_self]
    dst = dst[non_self]
    if src.numel() == 0:
        return torch.zeros(1, device=hidden.device, dtype=hidden.dtype)
    scores = (hidden[src] * torch.tanh(hidden[dst])).sum(dim=1)
    return pyg_softmax(scores, dst)


class TEENGCN(nn.Module):
    """Cosine-classifier GCN used by TEEN."""

    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.5, T=10.0):
        super().__init__()
        from torch_geometric.nn import GCNConv

        self.conv = GCNConv(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes, bias=False)
        self.dropout = dropout
        self.T = T

    def forward(self, x, edge_index):
        h = self.conv(x, edge_index)
        h = self.bn(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def cosine_forward(self, x, edge_index):
        h = self.forward(x, edge_index)
        h_norm = F.normalize(h, p=2, dim=-1)
        w_norm = F.normalize(self.fc.weight, p=2, dim=-1)
        logits = self.T * F.linear(h_norm, w_norm)
        return logits, h


class CosineGCN(nn.Module):
    """GCN with a linear head for base training and cosine inference."""

    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.5, T=10.0):
        super().__init__()
        from torch_geometric.nn import GCNConv

        self.conv = GCNConv(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout
        self.T = T

    def encode(self, x, edge_index):
        h = self.conv(x, edge_index)
        h = self.bn(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def forward(self, x, edge_index):
        h = self.encode(x, edge_index)
        logits = self.fc(h)
        return logits, h

    def cosine_forward(self, x, edge_index):
        h = self.encode(x, edge_index)
        h_norm = F.normalize(h, p=2, dim=-1)
        w_norm = F.normalize(self.fc.weight, p=2, dim=-1)
        logits = self.T * F.linear(h_norm, w_norm)
        return logits, h


class StandardBaseline:
    """BARE (fine-tuning) and JOINT (upper bound) baselines."""

    def __init__(self, task_loader, config, device, mode="bare"):
        self.task_loader = task_loader
        self.config = config
        self.device = device
        self.mode = mode
        self.use_amp = config.get("use_amp", False)
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        self.input_dim = task_loader.data.x.shape[1]
        self.num_classes = max(task_loader.all_classes) + 1
        self.gcn_hidden_dim = config.get("gcn_hidden_dim", 256)

        self.model = ClassificationGCN(
            self.input_dim,
            self.gcn_hidden_dim,
            self.num_classes,
            config.get("gcn_dropout", 0.5),
        ).to(device)

    def fit(self, trial):
        num_sessions = self.task_loader.sessions
        acc_matrix = []
        joint_acc_history = []

        if self.mode == "bare":
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.get("cls_lr", 0.01),
                weight_decay=self.config.get("cls_weight_decay", 5e-4),
            )

        for session_id in range(num_sessions):
            print(f"\n{'=' * 60}")
            print(f"Session {session_id} - {self.mode.upper()}")
            print(f"{'=' * 60}")

            curr_classes, all_classes, subgraph, joint_subgraph, _, _, _ = (
                self.task_loader.get_task(session_id)
            )

            if self.mode == "joint":
                self.model = ClassificationGCN(
                    self.input_dim,
                    self.gcn_hidden_dim,
                    self.num_classes,
                    self.config.get("gcn_dropout", 0.5),
                ).to(self.device)
                optimizer = optim.Adam(
                    self.model.parameters(),
                    lr=self.config.get("cls_lr", 0.01),
                    weight_decay=self.config.get("cls_weight_decay", 5e-4),
                )
                train_graph = joint_subgraph
                train_idx = []
                for s in range(session_id + 1):
                    train_idx.extend(self.task_loader.train_idx_per_task[s])
                train_classes = set(all_classes)
            else:
                train_graph = subgraph
                train_idx = self.task_loader.train_idx_per_task[session_id]
                train_classes = set(curr_classes)

            x = train_graph["x"].to(self.device)
            edge_index = train_graph["edge_index"].to(self.device)
            labels = train_graph["y"].to(self.device)
            loss_mask = _build_loss_mask(labels, train_idx, train_classes, self.device)

            self.model.train()
            pbar = tqdm(
                range(self.config.get("cls_epochs", 200)),
                desc=f"S{session_id} {self.mode.upper()}",
            )
            for _ in pbar:
                optimizer.zero_grad()
                with autocast("cuda", enabled=self.use_amp):
                    logits, _ = self.model(x, edge_index)
                    loss = F.cross_entropy(logits[loss_mask], labels[loss_mask])
                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            class_dst = max(all_classes) + 1
            acc_row, joint_res = _evaluate_all_tasks(
                self.model, self.task_loader, session_id, self.device, self.use_amp, class_dst
            )
            acc_matrix.append(acc_row)
            joint_acc_history.append(joint_res)

        return {"acc_matrix": acc_matrix, "joint_acc": joint_acc_history}


class RegularizedBaseline:
    """
    Sequential full-batch GCN baselines sharing the same training/evaluation loop.

    Supported modes:
    - ewc
    - mas
    - lwf
    - twp
    """

    def __init__(self, task_loader, config, device, mode):
        if mode not in {"ewc", "mas", "lwf", "twp"}:
            raise ValueError(f"Unsupported mode: {mode}")

        self.task_loader = task_loader
        self.config = config
        self.device = device
        self.mode = mode

        self.input_dim = task_loader.data.x.shape[1]
        self.num_classes = max(task_loader.all_classes) + 1
        self.gcn_hidden_dim = config.get("gcn_hidden_dim", 256)
        self.dropout = config.get("gcn_dropout", 0.5)

        self.model = ClassificationGCN(
            self.input_dim,
            self.gcn_hidden_dim,
            self.num_classes,
            self.dropout,
        ).to(device)

        self.ewc_strength = float(config.get("ewc_strength", 10000.0))
        self.mas_strength = float(config.get("mas_strength", 10000.0))
        self.lwf_lambda = float(config.get("lwf_lambda", 1.0))
        self.lwf_T = float(config.get("lwf_T", 2.0))
        self.twp_lambda_l = float(config.get("twp_lambda_l", 10000.0))
        self.twp_lambda_t = float(config.get("twp_lambda_t", 10000.0))
        self.twp_beta = float(config.get("twp_beta", 0.01))

        self.prev_model = None
        self.ewc_fisher = []
        self.ewc_optpar = []
        self.mas_fisher = []
        self.mas_optpar = []
        self.mas_seen_examples = 0
        self.twp_fisher_loss = []
        self.twp_fisher_att = []
        self.twp_optpar = []

    def _ewc_penalty(self):
        penalty = torch.zeros((), device=self.device)
        for fisher, optpar in zip(self.ewc_fisher, self.ewc_optpar):
            for p, f, opt in zip(self.model.parameters(), fisher, optpar):
                penalty = penalty + (self.ewc_strength * f * (p - opt).pow(2)).sum()
        return penalty

    def _mas_penalty(self):
        if not self.mas_fisher:
            return torch.zeros((), device=self.device)
        penalty = torch.zeros((), device=self.device)
        for p, f, opt in zip(self.model.parameters(), self.mas_fisher, self.mas_optpar):
            penalty = penalty + (self.mas_strength * f * (p - opt).pow(2)).sum()
        return penalty

    def _lwf_penalty(self, logits, prev_logits, old_class_dst, loss_mask):
        if old_class_dst <= 0:
            return torch.zeros((), device=self.device)
        return self.lwf_lambda * _distillation_loss(
            logits[loss_mask, :old_class_dst],
            prev_logits[loss_mask, :old_class_dst],
            self.lwf_T,
        )

    def _twp_penalty(self):
        penalty = torch.zeros((), device=self.device)
        for fisher_loss, fisher_att, optpar in zip(
            self.twp_fisher_loss, self.twp_fisher_att, self.twp_optpar
        ):
            for p, fl, fa, opt in zip(self.model.parameters(), fisher_loss, fisher_att, optpar):
                importance = self.twp_lambda_l * fl + self.twp_lambda_t * fa
                penalty = penalty + (importance * (p - opt).pow(2)).sum()
        return penalty

    def _current_task_stats(self, session_id):
        curr_classes, all_classes, subgraph, joint_subgraph, _, _, _ = (
            self.task_loader.get_task(session_id)
        )
        train_idx = self.task_loader.train_idx_per_task[session_id]
        x = subgraph["x"].to(self.device)
        edge_index = subgraph["edge_index"].to(self.device)
        labels = subgraph["y"].to(self.device)
        loss_mask = _build_loss_mask(labels, train_idx, curr_classes, self.device)
        class_dst = max(all_classes) + 1
        return curr_classes, all_classes, subgraph, joint_subgraph, x, edge_index, labels, loss_mask, class_dst

    def _update_ewc_importance(self, x, edge_index, labels, loss_mask):
        self.model.zero_grad()
        logits, _ = self.model(x, edge_index)
        loss = F.cross_entropy(logits[loss_mask], labels[loss_mask])
        loss.backward()
        self.ewc_fisher.append(
            [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone().pow(2)
             for p in self.model.parameters()]
        )
        self.ewc_optpar.append(_clone_params(self.model.parameters()))
        self.model.zero_grad()

    def _update_mas_importance(self, x, edge_index, labels, loss_mask, curr_classes):
        self.model.zero_grad()
        class_src = min(curr_classes)
        class_dst = max(curr_classes) + 1
        logits, _ = self.model(x, edge_index)
        importance_loss = logits[loss_mask, class_src:class_dst].pow(2).mean()
        importance_loss.backward()

        new_fisher = [
            torch.zeros_like(p) if p.grad is None else p.grad.detach().clone().pow(2)
            for p in self.model.parameters()
        ]
        n_new_examples = int(loss_mask.sum().item())
        if self.mas_fisher:
            total_examples = self.mas_seen_examples + n_new_examples
            self.mas_fisher = [
                (old * self.mas_seen_examples + new * n_new_examples) / total_examples
                for old, new in zip(self.mas_fisher, new_fisher)
            ]
            self.mas_seen_examples = total_examples
        else:
            self.mas_fisher = new_fisher
            self.mas_seen_examples = n_new_examples
        self.mas_optpar = _clone_params(self.model.parameters())
        self.model.zero_grad()

    def _update_twp_importance(self, x, edge_index, labels, loss_mask):
        self.model.zero_grad()
        logits, _ = self.model(x, edge_index)
        ce_loss = F.cross_entropy(logits[loss_mask], labels[loss_mask])
        ce_loss.backward()
        fisher_loss = [
            torch.zeros_like(p) if p.grad is None else p.grad.detach().clone().pow(2)
            for p in self.model.parameters()
        ]

        self.model.zero_grad()
        _, hidden = self.model(x, edge_index)
        att_scores = _edge_attention_scores(hidden, edge_index)
        att_loss = torch.norm(att_scores, p=2)
        att_loss.backward()
        fisher_att = [
            torch.zeros_like(p) if p.grad is None else p.grad.detach().clone().pow(2)
            for p in self.model.parameters()
        ]

        self.twp_fisher_loss.append(fisher_loss)
        self.twp_fisher_att.append(fisher_att)
        self.twp_optpar.append(_clone_params(self.model.parameters()))
        self.model.zero_grad()

    def fit(self, trial):
        num_sessions = self.task_loader.sessions
        acc_matrix = []
        joint_acc_history = []
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.get("cls_lr", 0.01),
            weight_decay=self.config.get("cls_weight_decay", 5e-4),
        )

        for session_id in range(num_sessions):
            print(f"\n{'=' * 60}")
            print(f"Session {session_id} - {self.mode.upper()}")
            print(f"{'=' * 60}")

            (
                curr_classes,
                all_classes,
                subgraph,
                joint_subgraph,
                x,
                edge_index,
                labels,
                loss_mask,
                class_dst,
            ) = self._current_task_stats(session_id)

            pbar = tqdm(
                range(self.config.get("cls_epochs", 200)),
                desc=f"S{session_id} {self.mode.upper()}",
            )
            for _ in pbar:
                self.model.train()

                logits, hidden = self.model(x, edge_index)
                ce_loss = F.cross_entropy(logits[loss_mask], labels[loss_mask])

                if self.mode == "ewc":
                    loss = ce_loss + self._ewc_penalty()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                elif self.mode == "mas":
                    loss = ce_loss + self._mas_penalty()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                elif self.mode == "lwf":
                    if session_id > 0:
                        with torch.no_grad():
                            prev_logits, _ = self.prev_model(x, edge_index)
                        old_classes = sorted(
                            set(
                                c
                                for prev_sid in range(session_id)
                                for c in self.task_loader.class_splits[prev_sid]
                            )
                        )
                        old_class_dst = max(old_classes) + 1 if old_classes else 0
                        loss = ce_loss + self._lwf_penalty(
                            logits, prev_logits, old_class_dst, loss_mask
                        )
                    else:
                        loss = ce_loss
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                else:
                    optimizer.zero_grad()
                    ce_loss.backward(retain_graph=True)
                    grad_norm = torch.zeros((), device=self.device)
                    for p in self.model.parameters():
                        if p.grad is not None:
                            grad_norm = grad_norm + p.grad.detach().abs().sum()
                    optimizer.zero_grad()
                    loss = ce_loss + self._twp_penalty() + self.twp_beta * grad_norm
                    loss.backward()
                    optimizer.step()

                pbar.set_postfix(loss=f"{loss.item():.4f}")

            if self.mode == "ewc":
                self._update_ewc_importance(x, edge_index, labels, loss_mask)
            elif self.mode == "mas":
                self._update_mas_importance(x, edge_index, labels, loss_mask, curr_classes)
            elif self.mode == "lwf":
                self.prev_model = copy.deepcopy(self.model).to(self.device)
                self.prev_model.eval()
                for param in self.prev_model.parameters():
                    param.requires_grad = False
            else:
                self._update_twp_importance(x, edge_index, labels, loss_mask)

            acc_row, joint_res = _evaluate_all_tasks(
                self.model, self.task_loader, session_id, self.device, False, class_dst
            )
            acc_matrix.append(acc_row)
            joint_acc_history.append(joint_res)

        return {"acc_matrix": acc_matrix, "joint_acc": joint_acc_history}


class CosineBaseline:
    """Cosine prototype baseline adapted to the current graph protocol."""

    def __init__(self, task_loader, config, device):
        self.task_loader = task_loader
        self.config = config
        self.device = device
        self.use_amp = config.get("use_amp", False)
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        self.input_dim = task_loader.data.x.shape[1]
        self.num_classes = max(task_loader.all_classes) + 1
        self.hidden_dim = config.get("gcn_hidden_dim", 256)
        self.temperature = float(config.get("cosine_T", 10.0))
        self.model = CosineGCN(
            self.input_dim,
            self.hidden_dim,
            self.num_classes,
            config.get("gcn_dropout", 0.5),
            self.temperature,
        ).to(device)

    def _update_prototypes(self, x, edge_index, labels, train_idx, curr_classes):
        self.model.eval()
        with torch.no_grad():
            _, embeds = self.model(x, edge_index)
            for cls in curr_classes:
                cls_indices = [idx for idx in train_idx if labels[idx].item() == cls]
                if not cls_indices:
                    continue
                cls_t = torch.tensor(cls_indices, device=self.device, dtype=torch.long)
                proto = embeds[cls_t].mean(dim=0)
                self.model.fc.weight.data[cls] = proto
                if self.model.fc.bias is not None:
                    self.model.fc.bias.data[cls] = 0.0

    def fit(self, trial):
        num_sessions = self.task_loader.sessions
        acc_matrix = []
        joint_acc_history = []

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.get("cls_lr", 0.01),
            weight_decay=self.config.get("cls_weight_decay", 5e-4),
        )

        for session_id in range(num_sessions):
            print(f"\n{'=' * 60}")
            print(f"Session {session_id} - COSINE")
            print(f"{'=' * 60}")

            curr_classes, all_classes, subgraph, joint_subgraph, _, _, _ = (
                self.task_loader.get_task(session_id)
            )
            train_idx = self.task_loader.train_idx_per_task[session_id]
            x = subgraph["x"].to(self.device)
            edge_index = subgraph["edge_index"].to(self.device)
            labels = subgraph["y"].to(self.device)

            if session_id == 0:
                loss_mask = _build_loss_mask(labels, train_idx, curr_classes, self.device)
                pbar = tqdm(
                    range(self.config.get("cls_epochs", 200)),
                    desc="S0 COSINE Base Training",
                )
                for _ in pbar:
                    optimizer.zero_grad()
                    with autocast("cuda", enabled=self.use_amp):
                        logits, _ = self.model(x, edge_index)
                        loss = F.cross_entropy(logits[loss_mask], labels[loss_mask])
                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    pbar.set_postfix(loss=f"{loss.item():.4f}")
            else:
                self._update_prototypes(x, edge_index, labels, train_idx, curr_classes)

            class_dst = max(all_classes) + 1
            acc_row, joint_res = _evaluate_all_tasks(
                self.model, self.task_loader, session_id, self.device, self.use_amp, class_dst
            )
            acc_matrix.append(acc_row)
            joint_acc_history.append(joint_res)

        return {"acc_matrix": acc_matrix, "joint_acc": joint_acc_history}


class TEENBaseline:
    """TEEN baseline under the current graph protocol."""

    def __init__(self, task_loader, config, device):
        self.task_loader = task_loader
        self.config = config
        self.device = device
        self.use_amp = config.get("use_amp", False)
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        self.input_dim = task_loader.data.x.shape[1]
        self.num_classes = max(task_loader.all_classes) + 1

        self.T = config.get("TEEN_T", 10.0)
        self.softmax_t = config.get("TEEN_softmax_t", 1.0)
        self.shift_weight = config.get("TEEN_shift_weight", 0.5)

        self.model = TEENGCN(
            self.input_dim,
            config.get("gcn_hidden_dim", 256),
            self.num_classes,
            config.get("gcn_dropout", 0.5),
            self.T,
        ).to(device)
        self.base_classes = 0

    def fit(self, trial):
        num_sessions = self.task_loader.sessions
        acc_matrix = []
        joint_acc_history = []

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.get("cls_lr", 0.01),
            weight_decay=self.config.get("cls_weight_decay", 5e-4),
        )

        for session_id in range(num_sessions):
            print(f"\n{'=' * 60}")
            print(f"Session {session_id} - TEEN")
            print(f"{'=' * 60}")

            curr_classes, all_classes, subgraph, joint_subgraph, _, _, _ = (
                self.task_loader.get_task(session_id)
            )
            train_idx = self.task_loader.train_idx_per_task[session_id]

            x = subgraph["x"].to(self.device)
            edge_index = subgraph["edge_index"].to(self.device)
            labels = subgraph["y"].to(self.device)

            if session_id == 0:
                self.base_classes = max(curr_classes) + 1
                loss_mask = _build_loss_mask(labels, train_idx, curr_classes, self.device)

                self.model.train()
                pbar = tqdm(
                    range(self.config.get("cls_epochs", 200)),
                    desc="S0 TEEN Base Training",
                )
                for _ in pbar:
                    optimizer.zero_grad()
                    with autocast("cuda", enabled=self.use_amp):
                        logits, _ = self.model.cosine_forward(x, edge_index)
                        loss = F.cross_entropy(logits[loss_mask], labels[loss_mask])
                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    pbar.set_postfix(loss=f"{loss.item():.4f}")
            else:
                self.model.eval()
                print(f"--> TEEN Phase 2: Prototype Calibration for new classes {curr_classes}...")
                with torch.no_grad():
                    with autocast("cuda", enabled=self.use_amp):
                        embeds = self.model(x, edge_index)

                    for cls in curr_classes:
                        cls_mask = torch.tensor(
                            [1 if labels[i].item() == cls else 0 for i in train_idx],
                            dtype=torch.bool,
                        )
                        if cls_mask.sum() > 0:
                            local_train_indices = torch.tensor(train_idx)[cls_mask]
                            proto = embeds[local_train_indices].mean(dim=0)
                            self.model.fc.weight.data[cls] = proto

                    base_protos = F.normalize(
                        self.model.fc.weight.data[:self.base_classes], p=2, dim=-1
                    )
                    class_src, class_dst = min(curr_classes), max(curr_classes) + 1
                    cur_protos = F.normalize(
                        self.model.fc.weight.data[class_src:class_dst], p=2, dim=-1
                    )

                    weights = torch.mm(cur_protos, base_protos.T) * self.softmax_t
                    norm_weights = torch.softmax(weights, dim=1)
                    delta_protos = F.normalize(torch.matmul(norm_weights, base_protos), p=2, dim=-1)

                    updated_protos = (
                        (1 - self.shift_weight) * cur_protos
                        + self.shift_weight * delta_protos
                    )
                    self.model.fc.weight.data[class_src:class_dst] = updated_protos

            class_dst = max(all_classes) + 1
            acc_row, joint_res = _evaluate_all_tasks(
                self.model, self.task_loader, session_id, self.device, self.use_amp, class_dst
            )
            acc_matrix.append(acc_row)
            joint_acc_history.append(joint_res)

        return {"acc_matrix": acc_matrix, "joint_acc": joint_acc_history}


def _evaluate_all_tasks(model, task_loader, session_id, device, use_amp, class_dst):
    print(f"\n--- Isolated Tests (Session {session_id}) ---")
    acc_row = []
    for tid in range(session_id + 1):
        res = _evaluate_robust(
            model,
            task_loader.subgraph_isolated[tid],
            task_loader.test_idx_per_task[tid],
            device,
            use_amp,
            class_dst,
        )
        acc_row.append(res)
        task_classes = task_loader.class_splits[tid]
        print(f"  Task {tid} (classes {task_classes}): Acc={res:.4f}")

    print(f"\n--- Joint Test (Session {session_id}) ---")
    joint_res = _evaluate_robust(
        model,
        task_loader.subgraph_joint[session_id],
        task_loader.test_idx_joint[session_id],
        device,
        use_amp,
        class_dst,
    )
    print(f"  Acc={joint_res:.4f}")
    return acc_row, joint_res


@torch.no_grad()
def _evaluate_robust(model, subgraph, test_idx, device, use_amp, class_dst=None):
    """Robust evaluation that aligns global IDs with the current subgraph."""
    if not test_idx:
        return 0.0

    model.eval()
    x = subgraph["x"].to(device)
    edge_index = subgraph["edge_index"].to(device)
    labels = subgraph["y"]

    with autocast("cuda", enabled=use_amp):
        if hasattr(model, "cosine_forward"):
            logits, _ = model.cosine_forward(x, edge_index)
        else:
            logits, _ = model(x, edge_index)

    if class_dst is not None:
        logits = logits[:, :class_dst]

    preds = logits.argmax(dim=1).cpu()
    true_labels = labels.cpu()
    target_nodes = sorted(subgraph["target_nodes"])
    g2l = {g: l for l, g in enumerate(target_nodes)}

    correct = 0
    total = 0
    for gid in test_idx:
        if gid in g2l:
            pred_idx = g2l[gid] if logits.size(0) == len(target_nodes) else gid
            label_idx = g2l[gid] if true_labels.size(0) == len(target_nodes) else gid
            if preds[pred_idx].item() == true_labels[label_idx].item():
                correct += 1
            total += 1

    return correct / total if total > 0 else 0.0

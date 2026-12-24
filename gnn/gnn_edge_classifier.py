"""
Classificação de arestas com GNN (PyTorch Geometric)
=====================================================

Grafo homogêneo: nós e arestas com variáveis contínuas e categóricas.
Tarefa: prever uma ou mais variáveis categóricas (discretas) de cada aresta.

Treino em mini-batches, de duas formas:
  * modo "graphs": muitos grafos (coluna graph_id) -> DataLoader agrupa vários
    grafos pequenos por batch; a divisão treino/val/teste é feita POR GRAFO.
  * modo "big": um único grafo grande -> LinkNeighborLoader amostra, para cada
    batch de arestas-alvo, só a vizinhança de k saltos necessária.
  * "auto" escolhe "big" quando há um só grafo e "graphs" quando há vários.

Inferência: o modelo é indutivo. Recebe grafos pequenos e novos e classifica
todas as suas arestas (EdgePredictor.predict ou o subcomando `predict`).

Formato de entrada (CSV ou DataFrame)
-------------------------------------
nodes: graph_id, node_id, <colunas de nó>
edges: graph_id, src, dst, <colunas de aresta>, <colunas-alvo (só no treino)>
(graph_id é opcional: sem ele, a tabela inteira é um grafo só.)

Uso
---
  python gnn_edge_classifier.py demo                 # dados sintéticos, modo graphs
  python gnn_edge_classifier.py demo --mode big      # dados sintéticos, grafo único
  python gnn_edge_classifier.py train --nodes n.csv --edges e.csv \
         --config cfg.json --out modelo.pt
  python gnn_edge_classifier.py predict --model modelo.pt \
         --nodes n_novos.csv --edges e_novos.csv --out pred.csv

cfg.json sobrescreve campos de Config, p.ex.:
  {"node_cont": ["idade"], "node_cat": ["tipo"], "edge_cont": ["valor"],
   "edge_cat": ["canal"], "targets": ["classe"], "undirected": false}

Dependências: torch, torch_geometric, pandas, numpy, scikit-learn.
O modo "big" usa LinkNeighborLoader (amostragem de vizinhos) se `pyg-lib` ou
`torch-sparse` estiverem instalados; senão cai no KHopEdgeLoader deste script.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch_geometric import seed_everything
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import BatchNorm, GINEConv


# =============================================================================
# 1. Configuração
# =============================================================================
@dataclass
class Config:
    # --- colunas ---
    graph_col: str = "graph_id"
    node_id_col: str = "node_id"
    src_col: str = "src"
    dst_col: str = "dst"
    node_cont: list = field(default_factory=list)   # contínuas dos nós
    node_cat: list = field(default_factory=list)    # categóricas dos nós
    edge_cont: list = field(default_factory=list)   # contínuas das arestas (entrada)
    edge_cat: list = field(default_factory=list)    # categóricas das arestas (entrada)
    targets: list = field(default_factory=list)     # categóricas das arestas a prever
    undirected: bool = False   # True: mensagens fluem nos dois sentidos e o
                               # classificador fica invariante à ordem (u, v)
    # --- modelo ---
    hidden: int = 128
    emb_dim: int = 16
    layers: int = 3            # 0 = baseline sem passagem de mensagens
    dropout: float = 0.2
    # --- treino ---
    mode: str = "auto"         # "auto" | "graphs" | "big"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 200
    patience: int = 20
    batch_graphs: int = 32             # modo graphs: grafos por batch
    batch_edges: int = 1024            # modo big: arestas-alvo por batch
    num_neighbors: tuple = (15, 10)    # modo big: vizinhos por salto (1 por camada)
    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 0


# =============================================================================
# 2. Pré-processamento (ajustado só no treino, salvo junto com o modelo)
# =============================================================================
class Preprocessor:
    """Converte tabelas em objetos Data. Categorias desconhecidas e NaN -> 0;
    contínuas padronizadas com média/desvio do treino e NaN -> 0 (= média)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.vocab: dict[str, list[str]] = {}
        self.stats: dict[str, tuple[float, float]] = {}
        self.classes: dict[str, list[str]] = {}

    # ---------- ajuste ----------
    def fit(self, nodes: pd.DataFrame, edges: pd.DataFrame) -> "Preprocessor":
        c = self.cfg
        for col in c.node_cat:
            self.vocab[f"n:{col}"] = self._levels(nodes[col])
        for col in c.edge_cat:
            self.vocab[f"e:{col}"] = self._levels(edges[col])
        for col in c.node_cont:
            self.stats[f"n:{col}"] = self._moments(nodes[col])
        for col in c.edge_cont:
            self.stats[f"e:{col}"] = self._moments(edges[col])
        for t in c.targets:
            self.classes[t] = self._levels(edges[t])
        return self

    @staticmethod
    def _levels(s):
        return sorted(s.dropna().astype(str).unique().tolist())

    @staticmethod
    def _moments(s):
        x = pd.to_numeric(s, errors="coerce")
        sd = float(x.std())
        return float(x.mean()), (sd if sd > 0 and np.isfinite(sd) else 1.0)

    # ---------- codificação ----------
    @staticmethod
    def _as_str(s):
        return s.map(lambda v: None if pd.isna(v) else str(v))

    def _cat(self, df, cols, prefix):
        if not cols:
            return torch.zeros((len(df), 0), dtype=torch.long)
        codes = [pd.Categorical(self._as_str(df[c]), categories=self.vocab[f"{prefix}:{c}"]).codes + 1
                 for c in cols]                      # -1 (desconhecido) vira 0
        return torch.tensor(np.stack(codes, 1), dtype=torch.long)

    def _cont(self, df, cols, prefix):
        if not cols:
            return torch.zeros((len(df), 0), dtype=torch.float)
        out = []
        for c in cols:
            mu, sd = self.stats[f"{prefix}:{c}"]
            out.append(((pd.to_numeric(df[c], errors="coerce") - mu) / sd).fillna(0.0).values)
        return torch.tensor(np.stack(out, 1), dtype=torch.float)

    def _targets(self, df):
        codes = [pd.Categorical(self._as_str(df[t]), categories=self.classes[t]).codes
                 for t in self.cfg.targets]          # -1 = sem rótulo (ignorado na perda)
        return torch.tensor(np.stack(codes, 1), dtype=torch.long)

    def transform(self, nodes: pd.DataFrame, edges: pd.DataFrame, with_targets: bool) -> Data:
        """Um grafo (tabelas já filtradas para um graph_id) -> Data.

        Atributos:
          x_cont, x_cat                         nós
          edge_index, edge_cont, edge_cat       arestas de passagem de mensagens
          label_edge_index, label_cont,
          label_cat, y                          arestas a classificar (1 por linha de `edges`)
        """
        c = self.cfg
        idmap = pd.Series(np.arange(len(nodes)), index=nodes[c.node_id_col].values)
        src = edges[c.src_col].map(idmap)
        dst = edges[c.dst_col].map(idmap)
        if src.isna().any() or dst.isna().any():
            raise ValueError("Há arestas apontando para nós ausentes na tabela de nós.")
        ei = torch.tensor(np.stack([src.values, dst.values]).astype(np.int64))
        ec, eca = self._cont(edges, c.edge_cont, "e"), self._cat(edges, c.edge_cat, "e")

        d = Data(num_nodes=len(nodes),
                 x_cont=self._cont(nodes, c.node_cont, "n"),
                 x_cat=self._cat(nodes, c.node_cat, "n"),
                 label_edge_index=ei, label_cont=ec, label_cat=eca)
        if c.undirected:  # mensagens nos dois sentidos, atributos duplicados
            d.edge_index = torch.cat([ei, ei.flip(0)], 1)
            d.edge_cont, d.edge_cat = ec.repeat(2, 1), eca.repeat(2, 1)
        else:
            d.edge_index, d.edge_cont, d.edge_cat = ei, ec, eca
        if with_targets:
            d.y = self._targets(edges)
        return d

    # ---------- (de)serialização ----------
    def state_dict(self):
        return {"vocab": self.vocab, "stats": {k: list(v) for k, v in self.stats.items()},
                "classes": self.classes}

    @classmethod
    def from_state(cls, cfg, st):
        p = cls(cfg)
        p.vocab, p.classes = st["vocab"], st["classes"]
        p.stats = {k: tuple(v) for k, v in st["stats"].items()}
        return p

    def cards(self, prefix, cols):
        return [len(self.vocab[f"{prefix}:{c}"]) + 1 for c in cols]   # +1 = desconhecido


# =============================================================================
# 3. Modelo
# =============================================================================
class FeatureEncoder(nn.Module):
    """Embeddings p/ categóricas + contínuas -> MLP -> vetor de dimensão `out_dim`."""

    def __init__(self, n_cont, cards, emb_dim, out_dim):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(k, emb_dim) for k in cards])
        in_dim = max(n_cont + emb_dim * len(cards), 1)
        self.mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))

    def forward(self, x_cont, x_cat):
        parts = [x_cont] + [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        z = torch.cat(parts, -1)
        if z.size(1) == 0:                      # sem atributos: entrada constante
            z = torch.ones(z.size(0), 1, device=z.device)
        return self.mlp(z)


class EdgeGNN(nn.Module):
    def __init__(self, n_node_cont, node_cards, n_edge_cont, edge_cards, num_classes,
                 hidden=128, emb_dim=16, layers=3, dropout=0.2, undirected=True):
        super().__init__()
        self.node_enc = FeatureEncoder(n_node_cont, node_cards, emb_dim, hidden)
        self.edge_enc = FeatureEncoder(n_edge_cont, edge_cards, emb_dim, hidden)
        self.convs = nn.ModuleList([
            GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                     edge_dim=hidden)
            for _ in range(layers)])
        self.norms = nn.ModuleList([BatchNorm(hidden) for _ in range(layers)])
        self.dropout, self.undirected = dropout, undirected
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(hidden, k))
            for k in num_classes])

    def encode(self, x_cont, x_cat, edge_index, edge_cont, edge_cat):
        h = self.node_enc(x_cont, x_cat)
        e = self.edge_enc(edge_cont, edge_cat)
        for conv, norm in zip(self.convs, self.norms):
            h = h + F.dropout(F.relu(norm(conv(h, edge_index, e))), self.dropout, self.training)
        return h

    def decode(self, h, e_label, label_index):
        hu, hv = h[label_index[0]], h[label_index[1]]
        if self.undirected:
            z = torch.cat([hu + hv, (hu - hv).abs(), e_label], -1)
        else:
            z = torch.cat([hu, hv, e_label], -1)
        return [head(z) for head in self.heads]      # uma lista de logits por alvo

    def forward(self, b):
        """Para batches de grafos inteiros (modo graphs e inferência)."""
        h = self.encode(b.x_cont, b.x_cat, b.edge_index, b.edge_cont, b.edge_cat)
        e = self.edge_enc(b.label_cont, b.label_cat)
        return self.decode(h, e, b.label_edge_index)


# =============================================================================
# 4. Iteradores de batches -> (logits, y)
# =============================================================================
def iter_graph_batches(model, loader, device):
    for b in loader:
        b = b.to(device)
        yield model(b), b.y


def iter_big_batches(model, loader, full: Data, device):
    """LinkNeighborLoader: edge_label carrega o id GLOBAL da aresta-alvo, usado
    para buscar seus atributos e rótulos no grafo completo."""
    for b in loader:
        b = b.to(device)
        ids = b.edge_label.cpu()
        h = model.encode(b.x_cont, b.x_cat, b.edge_index, b.edge_cont, b.edge_cat)
        e = model.edge_enc(full.label_cont[ids].to(device), full.label_cat[ids].to(device))
        yield model.decode(h, e, b.edge_label_index), full.y[ids].to(device)


def _has_neighbor_sampler():
    for mod in ("pyg_lib", "torch_sparse"):
        try:
            __import__(mod)
            return True
        except ImportError:
            pass
    return False


class KHopEdgeLoader:
    """Alternativa ao LinkNeighborLoader quando pyg-lib/torch-sparse não estão
    instalados: para cada batch de arestas-alvo, extrai a vizinhança COMPLETA de
    k saltos (sem amostragem). Mesma interface de saída do LinkNeighborLoader."""

    def __init__(self, data, num_hops, edge_label_index, edge_label, batch_size, shuffle):
        self.data, self.num_hops = data, num_hops
        self.eli, self.el = edge_label_index, edge_label
        self.batch_size, self.shuffle = batch_size, shuffle

    def __len__(self):
        return (self.el.numel() + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        from torch_geometric.utils import k_hop_subgraph
        d, n = self.data, self.el.numel()
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for chunk in order.split(self.batch_size):
            li = self.eli[:, chunk]
            subset, ei, mapping, emask = k_hop_subgraph(
                li.reshape(-1), max(self.num_hops, 1), d.edge_index,
                relabel_nodes=True, num_nodes=d.num_nodes)
            yield Data(num_nodes=subset.numel(), x_cont=d.x_cont[subset], x_cat=d.x_cat[subset],
                       edge_index=ei, edge_cont=d.edge_cont[emask], edge_cat=d.edge_cat[emask],
                       edge_label_index=mapping.view(2, -1), edge_label=self.el[chunk])


def multi_loss(outs, y, weights):
    loss = 0.0
    for k, o in enumerate(outs):
        if (y[:, k] >= 0).any():
            loss = loss + F.cross_entropy(o, y[:, k], weight=weights[k], ignore_index=-1)
    return loss


def run_epoch(model, batches, opt, weights, train):
    model.train(train)
    tot, n, Y, P = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for outs, y in batches:
            loss = multi_loss(outs, y, weights)
            if train and torch.is_tensor(loss):
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            tot += float(loss) * len(y)
            n += len(y)
            Y.append(y.cpu())
            P.append(torch.stack([o.argmax(-1) for o in outs], 1).cpu())
    Y, P = torch.cat(Y), torch.cat(P)
    f1 = []
    for k in range(Y.size(1)):
        m = Y[:, k] >= 0
        f1.append(f1_score(Y[m, k], P[m, k], average="macro") if m.any() else float("nan"))
    return tot / max(n, 1), f1, Y, P


# =============================================================================
# 5. Preparação dos dados e treino
# =============================================================================
def _ensure_graph_col(nodes, edges, cfg):
    if cfg.graph_col not in nodes.columns:
        nodes = nodes.assign(**{cfg.graph_col: 0})
    if cfg.graph_col not in edges.columns:
        edges = edges.assign(**{cfg.graph_col: 0})
    return nodes, edges


def _class_weights(y, prep, cfg, device):
    """Pesos inversos à frequência (classes desbalanceadas)."""
    w = []
    for k, t in enumerate(cfg.targets):
        yk = y[:, k][y[:, k] >= 0]
        cnt = torch.bincount(yk, minlength=len(prep.classes[t])).float()
        w.append((cnt.sum() / (len(cnt) * cnt.clamp(min=1))).to(device))
    return w


def train(nodes: pd.DataFrame, edges: pd.DataFrame, cfg: Config, out_path="modelo.pt",
          log_path=None):
    """Treina o modelo. As métricas de cada época são gravadas em `log_path`
    (CSV; padrão: `<out_path sem extensão>_log.csv`)."""
    seed_everything(cfg.seed)
    if log_path is None:
        log_path = os.path.splitext(out_path)[0] + "_log.csv"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nodes, edges = _ensure_graph_col(nodes, edges, cfg)
    gids = edges[cfg.graph_col].unique()
    mode = cfg.mode if cfg.mode != "auto" else ("big" if len(gids) == 1 else "graphs")
    print(f"Modo de treino: {mode} | grafos: {len(gids)} | arestas: {len(edges)} | device: {device}")

    if mode == "graphs":
        # ---- divisão POR GRAFO (indutiva, igual à inferência) ----
        rng = np.random.default_rng(cfg.seed)
        g = rng.permutation(gids)
        n_te, n_va = int(len(g) * cfg.test_frac), int(len(g) * cfg.val_frac)
        split_g = {"test": g[:n_te], "val": g[n_te:n_te + n_va], "train": g[n_te + n_va:]}
        tr_nodes = nodes[nodes[cfg.graph_col].isin(split_g["train"])]
        tr_edges = edges[edges[cfg.graph_col].isin(split_g["train"])]
        prep = Preprocessor(cfg).fit(tr_nodes, tr_edges)

        n_by_g = dict(tuple(nodes.groupby(cfg.graph_col, sort=False)))
        e_by_g = dict(tuple(edges.groupby(cfg.graph_col, sort=False)))
        datasets = {s: [prep.transform(n_by_g[i], e_by_g[i], True) for i in ids]
                    for s, ids in split_g.items()}
        loaders = {s: DataLoader(ds, batch_size=cfg.batch_graphs, shuffle=(s == "train"))
                   for s, ds in datasets.items()}
        make_iter = {s: (lambda m, s=s: iter_graph_batches(m, loaders[s], device)) for s in loaders}
        y_train = torch.cat([d.y for d in datasets["train"]])

    elif mode == "big":
        from torch_geometric.loader import LinkNeighborLoader
        # ---- divisão POR ARESTA dentro do grafo único ----
        E = len(edges)
        idx = np.arange(E)
        strat = edges[cfg.targets[0]].astype(str).values
        try:
            tr, tmp = train_test_split(idx, test_size=cfg.val_frac + cfg.test_frac,
                                       stratify=strat, random_state=cfg.seed)
            va, te = train_test_split(tmp, test_size=cfg.test_frac / (cfg.val_frac + cfg.test_frac),
                                      stratify=strat[tmp], random_state=cfg.seed)
        except ValueError:   # classe rara demais para estratificar
            tr, tmp = train_test_split(idx, test_size=cfg.val_frac + cfg.test_frac, random_state=cfg.seed)
            va, te = train_test_split(tmp, test_size=cfg.test_frac / (cfg.val_frac + cfg.test_frac),
                                      random_state=cfg.seed)
        # nós não têm rótulo: estatísticas de nó em todos; de aresta só no treino
        prep = Preprocessor(cfg).fit(nodes, edges.iloc[tr])
        full = prep.transform(nodes, edges, True)
        mp = Data(num_nodes=full.num_nodes, x_cont=full.x_cont, x_cat=full.x_cat,
                  edge_index=full.edge_index, edge_cont=full.edge_cont, edge_cat=full.edge_cat)
        nn_list = list(cfg.num_neighbors)
        nn_list = (nn_list + [nn_list[-1]] * cfg.layers)[:max(cfg.layers, 1)]
        use_sampler = _has_neighbor_sampler()
        if not use_sampler:
            print("Aviso: pyg-lib/torch-sparse ausentes -> usando KHopEdgeLoader "
                  "(vizinhança completa, sem amostragem).")
        loaders = {}
        for s, ids in {"train": tr, "val": va, "test": te}.items():
            ids_t = torch.as_tensor(ids, dtype=torch.long)
            kw = dict(edge_label_index=full.label_edge_index[:, ids_t], edge_label=ids_t,
                      batch_size=cfg.batch_edges, shuffle=(s == "train"))
            loaders[s] = (LinkNeighborLoader(mp, num_neighbors=nn_list, **kw) if use_sampler
                          else KHopEdgeLoader(mp, num_hops=cfg.layers, **kw))
        make_iter = {s: (lambda m, s=s: iter_big_batches(m, loaders[s], full, device)) for s in loaders}
        y_train = full.y[tr]
    else:
        raise ValueError(f"mode inválido: {cfg.mode}")

    # ---- modelo ----
    model_kwargs = dict(
        n_node_cont=len(cfg.node_cont), node_cards=prep.cards("n", cfg.node_cat),
        n_edge_cont=len(cfg.edge_cont), edge_cards=prep.cards("e", cfg.edge_cat),
        num_classes=[len(prep.classes[t]) for t in cfg.targets],
        hidden=cfg.hidden, emb_dim=cfg.emb_dim, layers=cfg.layers,
        dropout=cfg.dropout, undirected=cfg.undirected)
    model = EdgeGNN(**model_kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=cfg.patience // 3)
    weights = _class_weights(y_train, prep, cfg, device)

    # ---- laço de treino com early stopping no F1-macro de validação ----
    log_cols = (["epoch", "lr", "train_loss", "val_loss"]
                + [f"train_f1_{t}" for t in cfg.targets] + ["train_f1_mean"]
                + [f"val_f1_{t}" for t in cfg.targets] + ["val_f1_mean"]
                + ["best_val_f1_mean", "is_best", "wait", "epoch_time_s"])
    log_file = open(log_path, "w", newline="", encoding="utf-8")
    log_writer = csv.DictWriter(log_file, fieldnames=log_cols)
    log_writer.writeheader()
    print(f"Log de treino por época: {log_path}")

    best, best_state, wait = -1.0, None, 0
    try:
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.perf_counter()
            lr = opt.param_groups[0]["lr"]   # lr usada nesta época (antes do sched.step)
            tr_loss, tr_f1, _, _ = run_epoch(model, make_iter["train"](model), opt, weights, True)
            va_loss, va_f1, _, _ = run_epoch(model, make_iter["val"](model), opt, weights, False)
            score = float(np.nanmean(va_f1))
            sched.step(score)
            is_best = score > best
            if is_best:
                best, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1

            row = {"epoch": epoch, "lr": lr, "train_loss": tr_loss, "val_loss": va_loss,
                   "train_f1_mean": float(np.nanmean(tr_f1)), "val_f1_mean": score,
                   "best_val_f1_mean": best, "is_best": int(is_best), "wait": wait,
                   "epoch_time_s": round(time.perf_counter() - t0, 3)}
            row.update({f"train_f1_{t}": tr_f1[k] for k, t in enumerate(cfg.targets)})
            row.update({f"val_f1_{t}": va_f1[k] for k, t in enumerate(cfg.targets)})
            log_writer.writerow(row)
            log_file.flush()   # garante o registro mesmo se o treino for interrompido

            if epoch == 1 or epoch % 5 == 0:
                print(f"época {epoch:03d} | loss treino {tr_loss:.4f} | loss val {va_loss:.4f} | "
                      f"F1 val {[round(f, 3) for f in va_f1]}")
            if wait >= cfg.patience:
                print(f"Early stopping na época {epoch} (melhor F1 val médio = {best:.4f})")
                break
    finally:
        log_file.close()

    model.load_state_dict(best_state)

    # ---- teste ----
    _, te_f1, Y, P = run_epoch(model, make_iter["test"](model), opt, weights, False)
    print("\n===== TESTE =====")
    for k, t in enumerate(cfg.targets):
        m = Y[:, k] >= 0
        labels = list(range(len(prep.classes[t])))
        print(f"\nAlvo '{t}' — F1-macro = {te_f1[k]:.4f}")
        print(classification_report(Y[m, k], P[m, k], labels=labels,
                                    target_names=prep.classes[t], digits=3, zero_division=0))

    torch.save({"model_state": model.cpu().state_dict(), "model_kwargs": model_kwargs,
                "config": asdict(cfg), "prep": prep.state_dict()}, out_path)
    print(f"Modelo salvo em {out_path}")
    return out_path


# =============================================================================
# 6. Inferência em grafos pequenos
# =============================================================================
class EdgePredictor:
    def __init__(self, path, device=None):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg_d = ck["config"]
        cfg_d["num_neighbors"] = tuple(cfg_d["num_neighbors"])
        self.cfg = Config(**cfg_d)
        self.prep = Preprocessor.from_state(self.cfg, ck["prep"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = EdgeGNN(**ck["model_kwargs"])
        self.model.load_state_dict(ck["model_state"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, nodes: pd.DataFrame, edges: pd.DataFrame, batch_size=64) -> pd.DataFrame:
        """Recebe um ou vários grafos pequenos e devolve `edges` com as colunas
        pred_<alvo> (classe prevista) e prob_<alvo> (probabilidade dessa classe)."""
        c = self.cfg
        nodes, edges = _ensure_graph_col(nodes, edges, c)
        n_by_g = dict(tuple(nodes.groupby(c.graph_col, sort=False)))
        parts, datas = [], []
        for gid, e_g in edges.groupby(c.graph_col, sort=False):
            parts.append(e_g)
            datas.append(self.prep.transform(n_by_g[gid], e_g, with_targets=False))
        probs = [[] for _ in c.targets]
        for b in DataLoader(datas, batch_size=batch_size, shuffle=False):
            outs = self.model(b.to(self.device))
            for k, o in enumerate(outs):
                probs[k].append(o.softmax(-1).cpu())
        out = pd.concat(parts).copy()
        for k, t in enumerate(c.targets):
            p = torch.cat(probs[k])
            conf, cls = p.max(-1)
            out[f"pred_{t}"] = np.array(self.prep.classes[t], dtype=object)[cls.numpy()]
            out[f"prob_{t}"] = conf.numpy()
        return out


# =============================================================================
# 7. Dados sintéticos para demonstração
# =============================================================================
def make_synthetic(n_graphs=300, seed=0, n_min=10, n_max=40):
    """Rótulos que dependem dos dois nós, da aresta e da estrutura (grau)."""
    rng = np.random.default_rng(seed)
    N, E = [], []
    for g in range(n_graphs):
        n = int(rng.integers(n_min, n_max + 1))
        m = 2 * n
        x1, x2 = rng.normal(size=n), rng.normal(size=n)
        tipo = rng.choice(["A", "B", "C"], size=n)
        u = rng.integers(0, n, m)
        v = (u + rng.integers(1, n, m)) % n            # sem laços
        ec1 = rng.normal(size=m)
        canal = rng.choice(["x", "y"], size=m)
        deg = np.bincount(np.r_[u, v], minlength=n)
        s = x1[u] * x1[v] + 0.5 * ec1 + 1.0 * (tipo[u] == tipo[v]) + 0.5 * (canal == "y")
        classe = np.where(s < 0, "baixo", np.where(s < 1.0, "medio", "alto"))
        status = np.where(deg[u] + deg[v] > 8, "hub", "periferia")   # depende da estrutura
        N.append(pd.DataFrame({"graph_id": g, "node_id": np.arange(n), "n_c1": x1,
                               "n_c2": x2, "n_tipo": tipo}))
        E.append(pd.DataFrame({"graph_id": g, "src": u, "dst": v, "e_c1": ec1,
                               "e_canal": canal, "classe": classe, "status": status}))
    return pd.concat(N, ignore_index=True), pd.concat(E, ignore_index=True)


def demo(mode="graphs", epochs=60):
    cfg = Config(node_cont=["n_c1", "n_c2"], node_cat=["n_tipo"],
                 edge_cont=["e_c1"], edge_cat=["e_canal"],
                 targets=["classe", "status"], undirected=True,
                 mode=mode, epochs=epochs, patience=15)
    nodes, edges = make_synthetic(n_graphs=300, seed=0)
    if mode == "big":   # junta tudo num grafo grande para testar o LinkNeighborLoader
        off = nodes.groupby("graph_id").size().cumsum().shift(fill_value=0)
        nodes = nodes.assign(node_id=nodes.node_id + nodes.graph_id.map(off), graph_id=0)
        edges = edges.assign(src=edges.src + edges.graph_id.map(off),
                             dst=edges.dst + edges.graph_id.map(off), graph_id=0)
    path = train(nodes, edges, cfg, out_path=f"demo_{mode}.pt")

    # ---- inferência em grafos pequenos NOVOS ----
    new_nodes, new_edges = make_synthetic(n_graphs=5, seed=123, n_min=8, n_max=15)
    truth = new_edges[cfg.targets].copy()
    pred = EdgePredictor(path).predict(new_nodes, new_edges.drop(columns=cfg.targets))
    print("\n===== INFERÊNCIA EM 5 GRAFOS PEQUENOS NOVOS =====")
    print(pred.head(10).to_string(index=False))
    for t in cfg.targets:
        acc = (pred[f"pred_{t}"].values == truth.loc[pred.index, t].values).mean()
        print(f"acurácia '{t}': {acc:.3f}")


# =============================================================================
# 8. CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo")
    d.add_argument("--mode", default="graphs", choices=["graphs", "big"])
    d.add_argument("--epochs", type=int, default=60)

    t = sub.add_parser("train")
    t.add_argument("--nodes", required=True)
    t.add_argument("--edges", required=True)
    t.add_argument("--config", required=True, help="JSON com campos de Config")
    t.add_argument("--out", default="modelo.pt")
    t.add_argument("--log", default=None,
                   help="CSV com métricas por época (padrão: <out>_log.csv)")

    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--nodes", required=True)
    p.add_argument("--edges", required=True)
    p.add_argument("--out", default="predicoes.csv")

    a = ap.parse_args()
    if a.cmd == "demo":
        demo(a.mode, a.epochs)
    elif a.cmd == "train":
        with open(a.config) as f:
            cfg = Config(**json.load(f))
        train(pd.read_csv(a.nodes), pd.read_csv(a.edges), cfg, a.out, log_path=a.log)
    elif a.cmd == "predict":
        pred = EdgePredictor(a.model).predict(pd.read_csv(a.nodes), pd.read_csv(a.edges))
        pred.to_csv(a.out, index=False)
        print(f"Predições salvas em {a.out} ({len(pred)} arestas)")


if __name__ == "__main__":
    main()

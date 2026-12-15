"""
AlphaZero PUCT Monte Carlo Tree Search (MCTS) backed by Cython move generation
and AlphaZeroResNet policy/value evaluation.
"""

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
import numpy as np

from alphazero_game import (
    ACTION_SIZE,
    encode_move,
    encode_state,
    encode_state_v2,
    get_legal_moves,
    popcount,
)

if TYPE_CHECKING:
    from alphazero_net import AlphaZeroResNet

try:
    import tablebase as _tb
    _TABLEBASE_AVAILABLE = True
except Exception:
    _tb = None
    _TABLEBASE_AVAILABLE = False


def lookup_tablebase_value(my_bb: int, opp_bb: int, my_drops: int, opp_drops: int) -> Optional[float]:
    """Return exact +1.0 / -1.0 / 0.0 from 6-piece endgame tablebase if available, else None."""
    if not _TABLEBASE_AVAILABLE or my_drops != 0 or opp_drops != 0:
        return None
    if popcount(my_bb) + popcount(opp_bb) > _tb.MAX_TOTAL_PIECES:
        return None
    if popcount(my_bb) <= 2 or popcount(opp_bb) <= 2:
        return None
    try:
        cw, cb, _ = _tb.canonicalize(my_bb, opp_bb, 0)
        idx = _tb.position_to_index(cw, cb)
        res = _tb.table.get(idx)
        if res == _tb.WIN:
            return 1.0
        if res == _tb.LOSS:
            return -1.0
        if res == _tb.DRAW:
            return 0.0
    except Exception:
        return None
    return None


def terminal_value(
    my_bb: int,
    opp_bb: int,
    my_drops: int,
    opp_drops: int,
    legal_moves: Optional[List[Tuple[int, int, bool, int, int]]] = None,
) -> Optional[float]:
    """Return +1.0 / -1.0 if state is terminal for current player, else None."""
    if my_drops == 0 and opp_drops == 0:
        if popcount(my_bb) <= 2:
            return -1.0
        if popcount(opp_bb) <= 2:
            return 1.0
        if legal_moves is None:
            legal_moves = get_legal_moves(my_bb, opp_bb, my_drops)
        if not legal_moves:
            return -1.0
    return None


class MCTSNode:
    """Tree node storing visit counts, mean action values, and policy priors."""

    __slots__ = (
        "my_bb",
        "opp_bb",
        "my_drops",
        "opp_drops",
        "ply",
        "prior",
        "visit_count",
        "value_sum",
        "in_flight",
        "children",
        "moves",
        "is_expanded",
    )

    def __init__(
        self,
        my_bb: int,
        opp_bb: int,
        my_drops: int,
        opp_drops: int,
        ply: int,
        prior: float = 0.0,
    ):
        self.my_bb = my_bb
        self.opp_bb = opp_bb
        self.my_drops = my_drops
        self.opp_drops = opp_drops
        self.ply = ply
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.in_flight = 0
        self.children: Dict[int, "MCTSNode"] = {}
        self.moves: Dict[int, Tuple[int, int, bool, int, int]] = {}
        self.is_expanded = False

    def q_value(self, virtual_loss: float = 1.0) -> float:
        total_visits = self.visit_count + self.in_flight
        if total_visits == 0:
            return 0.0
        return (self.value_sum + self.in_flight * virtual_loss) / total_visits


class AlphaZeroMCTS:
    """PUCT MCTS search for Nine Men's Morris."""

    def __init__(
        self,
        model: "AlphaZeroResNet",
        num_simulations: int = 100,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        max_plies: int = 120,
        batch_size: int = 16,
        virtual_loss: float = 1.0,
        use_tablebase: bool = True,
        arch: Optional[str] = None,
    ):
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.max_plies = max_plies
        self.batch_size = max(1, batch_size)
        self.virtual_loss = virtual_loss
        self.use_tablebase = use_tablebase and _TABLEBASE_AVAILABLE
        self.arch = arch or getattr(model, "arch", "resnet")
        self.encode_fn = encode_state_v2 if self.arch == "resmlp" else encode_state

    def _expand_with_eval(
        self,
        node: MCTSNode,
        legal_moves: List[Tuple[int, int, bool, int, int]],
        logits: np.ndarray,
        value: float,
        add_noise: bool = False,
    ) -> float:
        action_ids = [encode_move(node.my_bb, node.opp_bb, m) for m in legal_moves]
        legal_logits = logits[action_ids]
        legal_logits = legal_logits - np.max(legal_logits)
        priors = np.exp(legal_logits)
        priors /= np.sum(priors)

        if add_noise and len(priors) > 0:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(priors))
            priors = (1.0 - self.dirichlet_eps) * priors + self.dirichlet_eps * noise

        is_drop = node.my_drops > 0
        next_my_drops = node.opp_drops
        next_opp_drops = node.my_drops - 1 if is_drop else 0

        for move, action_id, prior in zip(legal_moves, action_ids, priors):
            new_my, new_opp, _, _, _ = move
            node.moves[action_id] = move
            node.children[action_id] = MCTSNode(
                my_bb=new_opp,
                opp_bb=new_my,
                my_drops=next_my_drops,
                opp_drops=next_opp_drops,
                ply=node.ply + 1,
                prior=float(prior),
            )

        node.is_expanded = True
        return float(value)

    def _expand(self, node: MCTSNode, add_noise: bool = False) -> float:
        legal_moves = get_legal_moves(node.my_bb, node.opp_bb, node.my_drops)
        term = terminal_value(node.my_bb, node.opp_bb, node.my_drops, node.opp_drops, legal_moves)
        if term is not None:
            node.is_expanded = True
            return term

        if node.ply >= self.max_plies:
            node.is_expanded = True
            return 0.0

        state_planes = self.encode_fn(node.my_bb, node.opp_bb, node.my_drops, node.opp_drops, node.ply)
        logits, value = self.model.predict(state_planes)
        return self._expand_with_eval(node, legal_moves, logits, value, add_noise=add_noise)

    def _select_child(self, node: MCTSNode) -> Tuple[int, MCTSNode]:
        sqrt_total = math.sqrt(max(1, node.visit_count + node.in_flight))
        best_score = -float("inf")
        best_action = -1
        best_child = None

        for action_id, child in node.children.items():
            # Child stores value from opponent's perspective, so negate Q.
            q = -child.q_value(self.virtual_loss)
            u = self.c_puct * child.prior * sqrt_total / (1 + child.visit_count + child.in_flight)
            score = q + u
            if score > best_score:
                best_score = score
                best_action = action_id
                best_child = child

        return best_action, best_child

    def search(
        self,
        my_bb: int,
        opp_bb: int,
        my_drops: int,
        opp_drops: int,
        ply: int = 0,
        add_noise: bool = True,
        root_node: Optional[MCTSNode] = None,
        num_simulations_override: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[int, Tuple[int, int, bool, int, int]], MCTSNode]:
        """Run MCTS simulations (batched with virtual loss) and return visit-count policy pi."""
        if (
            root_node is not None
            and root_node.my_bb == my_bb
            and root_node.opp_bb == opp_bb
            and root_node.my_drops == my_drops
            and root_node.opp_drops == opp_drops
        ):
            root = root_node
            if not root.is_expanded:
                self._expand(root, add_noise=add_noise)
            elif add_noise and root.children:
                noise = np.random.dirichlet([self.dirichlet_alpha] * len(root.children))
                for child, n_val in zip(root.children.values(), noise):
                    child.prior = (1.0 - self.dirichlet_eps) * child.prior + self.dirichlet_eps * float(n_val)
        else:
            root = MCTSNode(my_bb, opp_bb, my_drops, opp_drops, ply)
            self._expand(root, add_noise=add_noise)

        if not root.children:
            return np.zeros(ACTION_SIZE, dtype=np.float32), {}, root

        target_sims = self.num_simulations if num_simulations_override is None else num_simulations_override
        sims_done = 0
        while sims_done < target_sims:
            cur_batch = min(self.batch_size, target_sims - sims_done)
            paths: List[List[MCTSNode]] = []
            pending_leaves: Dict[int, Tuple[MCTSNode, List[Tuple[int, int, bool, int, int]]]] = {}
            terminal_vals: Dict[int, float] = {}

            for _ in range(cur_batch):
                node = root
                path = [node]
                node.in_flight += 1

                while node.is_expanded and node.children:
                    _, node = self._select_child(node)
                    node.in_flight += 1
                    path.append(node)

                paths.append(path)
                nid = id(node)
                if nid not in pending_leaves and nid not in terminal_vals:
                    legal_moves = get_legal_moves(node.my_bb, node.opp_bb, node.my_drops)
                    term = terminal_value(node.my_bb, node.opp_bb, node.my_drops, node.opp_drops, legal_moves)
                    if term is not None:
                        node.is_expanded = True
                        terminal_vals[nid] = term
                    elif self.use_tablebase:
                        tb_val = lookup_tablebase_value(node.my_bb, node.opp_bb, node.my_drops, node.opp_drops)
                        if tb_val is not None:
                            node.is_expanded = True
                            terminal_vals[nid] = tb_val
                        elif node.ply >= self.max_plies:
                            node.is_expanded = True
                            terminal_vals[nid] = 0.0
                        else:
                            pending_leaves[nid] = (node, legal_moves)
                    elif node.ply >= self.max_plies:
                        node.is_expanded = True
                        terminal_vals[nid] = 0.0
                    else:
                        pending_leaves[nid] = (node, legal_moves)

            if pending_leaves:
                leaf_items = list(pending_leaves.items())
                states_batch = np.stack([
                    self.encode_fn(leaf.my_bb, leaf.opp_bb, leaf.my_drops, leaf.opp_drops, leaf.ply)
                    for _, (leaf, _) in leaf_items
                ]).astype(np.float32)
                logits_batch, values_batch = self.model.predict_batch(states_batch)

                for i, (nid, (leaf, legal_moves)) in enumerate(leaf_items):
                    terminal_vals[nid] = self._expand_with_eval(
                        leaf, legal_moves, logits_batch[i], float(values_batch[i]), add_noise=False
                    )

            for path in paths:
                value = terminal_vals[id(path[-1])]
                for path_node in reversed(path):
                    path_node.in_flight -= 1
                    path_node.visit_count += 1
                    path_node.value_sum += value
                    value = -value

            sims_done += cur_batch

        pi = np.zeros(ACTION_SIZE, dtype=np.float32)
        total_visits = sum(child.visit_count for child in root.children.values())
        if total_visits > 0:
            for action_id, child in root.children.items():
                pi[action_id] = child.visit_count / total_visits

        return pi, root.moves, root

    def select_move(
        self,
        my_bb: int,
        opp_bb: int,
        my_drops: int,
        opp_drops: int,
        ply: int = 0,
        temperature: float = 0.0,
        add_noise: bool = False,
    ) -> Tuple[Optional[Tuple[int, int, bool, int, int]], np.ndarray]:
        """Select a move and return (move_tuple, pi)."""
        pi, moves, root = self.search(my_bb, opp_bb, my_drops, opp_drops, ply=ply, add_noise=add_noise)
        if not moves:
            return None, pi

        action_ids = list(moves.keys())
        visits = np.array([root.children[a].visit_count for a in action_ids], dtype=np.float64)

        if temperature <= 1e-6:
            chosen_idx = int(np.argmax(visits))
        else:
            probs = visits ** (1.0 / temperature)
            probs /= np.sum(probs)
            chosen_idx = int(np.random.choice(len(action_ids), p=probs))

        chosen_action = action_ids[chosen_idx]
        return moves[chosen_action], pi

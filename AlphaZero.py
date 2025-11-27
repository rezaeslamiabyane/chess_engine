import chess
import torch
import torch.nn as nn
import torch.optim as optim
import random
import math
import pickle

PROMOS = [None, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]
ACTION_DIM = 64 * 64 * len(PROMOS)

# ----------------- Neural Network -----------------
class AlphaZeroNet(nn.Module):
    def __init__(self, action_dim=ACTION_DIM):
        super().__init__()
        self.conv1 = nn.Conv2d(12, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.fc_shared = nn.Linear(128*8*8, 512)
        self.fc_policy = nn.Linear(512, action_dim)
        self.fc_value = nn.Linear(512, 1)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.to(next(self.parameters()).device)
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc_shared(x))
        policy_logits = self.fc_policy(x)
        policy = torch.softmax(policy_logits, dim=-1)
        value = torch.tanh(self.fc_value(x)).squeeze(-1)
        return policy, value

# ----------------- Chess Environment -----------------
class ChessEnv:
    def __init__(self):
        self.board = chess.Board()

    def reset(self):
        self.board.reset()
        return self.get_state()

    def get_state(self):
        state = torch.zeros(12,8,8)
        for sq, piece in self.board.piece_map().items():
            plane = piece.piece_type - 1
            if piece.color == chess.BLACK:
                plane += 6
            row, col = divmod(sq, 8)
            state[plane, row, col] = 1
        return state

    def legal_actions(self):
        return list(self.board.legal_moves)

    def step(self, move):
        self.board.push(move)
        done = self.board.is_game_over()
        reward = 0
        if done:
            result = self.board.result()
            if result == "1-0": reward = 1
            elif result == "0-1": reward = -1
            else: reward = 0
        return self.get_state(), reward, done

# ----------------- Move <-> Index Mapping -----------------
def move_to_index(move):
    from_sq = move.from_square
    to_sq = move.to_square
    promo = PROMOS.index(move.promotion) if move.promotion else 0
    return from_sq * 64 * len(PROMOS) + to_sq * len(PROMOS) + promo

def index_to_move(idx):
    from_sq = idx // (64*len(PROMOS))
    to_sq = (idx % (64*len(PROMOS))) // len(PROMOS)
    promo = PROMOS[idx % len(PROMOS)]
    return chess.Move(from_sq, to_sq, promotion=promo)

# ----------------- MCTS Node -----------------
class MCTSNode:
    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = {}
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.P = 0.0

    def is_leaf(self):
        return len(self.children) == 0

# ----------------- MCTS -----------------
class MCTS:
    def __init__(self, model, simulations=25, cpuct=1.0, device="cpu"):
        self.model = model
        self.simulations = simulations
        self.cpuct = cpuct
        self.device = device

    def run(self, env):
        root = MCTSNode(env.get_state())
        policy, _ = self.model(root.state.to(self.device))
        policy = policy.detach().cpu().numpy().flatten()

        for move in env.legal_actions():
            idx = move_to_index(move)
            child = MCTSNode(None, parent=root)
            child.P = policy[idx]
            root.children[move] = child

        for _ in range(self.simulations):
            node, path, env_copy = self.select(root, env)
            value = self.expand(node, env_copy)
            self.propagate(path, value)

        return self.get_policy(root)

    def select(self, node, env):
        path = [node]
        env_copy = pickle.loads(pickle.dumps(env))
        while not node.is_leaf():
            best_score = -float("inf")
            best_move = None
            best_child = None
            for move, child in node.children.items():
                uct = child.Q + self.cpuct * child.P * math.sqrt(node.N + 1) / (1 + child.N)
                if uct > best_score:
                    best_score = uct
                    best_move = move
                    best_child = child
            node = best_child
            _, _, _ = env_copy.step(best_move)
            path.append(node)
        return node, path, env_copy

    def expand(self, node, env):
        if node.state is None:
            node.state = env.get_state()
        policy, value = self.model(node.state.to(self.device))
        policy = policy.detach().cpu().numpy().flatten()
        for move in env.legal_actions():
            idx = move_to_index(move)
            child = MCTSNode(None, parent=node)
            child.P = policy[idx]
            node.children[move] = child
        return value.item()

    def propagate(self, path, value):
        for node in reversed(path):
            node.N += 1
            node.W += value
            node.Q = node.W / node.N
            value = -value

    def get_policy(self, root, temperature=1.0):
        visits = [child.N for child in root.children.values()]
        moves = list(root.children.keys())
        if temperature == 0:
            best_move = moves[visits.index(max(visits))]
            probs = [1 if m == best_move else 0 for m in moves]
        else:
            visits = [v ** (1/temperature) for v in visits]
            s = sum(visits)
            probs = [v/s for v in visits]
        policy = torch.zeros(ACTION_DIM)
        for move, p in zip(moves, probs):
            idx = move_to_index(move)
            policy[idx] = p
        return policy

# ----------------- Training Loop -----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AlphaZeroNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

num_iterations = 100    
games_per_iteration = 20
epochs = 5
batch_size = 32
num_simulations = 50

for it in range(num_iterations):
    D = []
    for g in range(games_per_iteration):
        env = ChessEnv()
        state = env.reset()
        done = False
        states, policies = [], []
        while not done:
            policy = MCTS(model, simulations=num_simulations, device=device).run(env)
            states.append(state)
            policies.append(policy)
            idx = random.choices(range(ACTION_DIM), weights=policy.tolist())[0]
            move = index_to_move(idx)
            state, _, done = env.step(move)

        result = env.board.result(claim_draw=True)
        if result == "1-0": z = 1.0
        elif result == "0-1": z = -1.0
        else: z = 0.0

        for s, p in zip(states, policies):
            D.append((s, p, z))

    # Train
    for epoch in range(epochs):
        random.shuffle(D)
        for i in range(0, len(D), batch_size):
            batch = D[i:i+batch_size]
            states_b = torch.stack([b[0] for b in batch]).to(device)
            target_policies = torch.stack([b[1] for b in batch]).to(device)
            target_values = torch.tensor([b[2] for b in batch], dtype=torch.float32).to(device)

            optimizer.zero_grad()
            pred_policies, pred_values = model(states_b)

            value_loss = nn.MSELoss()(pred_values.squeeze(), target_values)
            policy_loss = -(target_policies * torch.log(pred_policies + 1e-8)).sum(dim=1).mean()
            loss = value_loss + policy_loss

            loss.backward()
            optimizer.step()

    torch.save({
        'iteration': it+1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, f'checkpoint_iteration.pt')

    print(f"Iteration {it+1}/{num_iterations} completed. Checkpoint saved.")

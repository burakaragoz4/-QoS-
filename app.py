
import random
import heapq
from typing import Dict, List, Tuple

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

Graph = Dict[str, Dict[str, Dict[str, float]]]

graph: Graph = {
    "A": {
        "B": {"latency": 10, "packet_loss": 0.04, "bandwidth": 70},
        "C": {"latency": 18, "packet_loss": 0.01, "bandwidth": 95},
    },
    "B": {
        "D": {"latency": 12, "packet_loss": 0.06, "bandwidth": 60},
        "E": {"latency": 20, "packet_loss": 0.02, "bandwidth": 90},
    },
    "C": {
        "D": {"latency": 8, "packet_loss": 0.03, "bandwidth": 80},
        "E": {"latency": 14, "packet_loss": 0.01, "bandwidth": 100},
    },
    "D": {
        "F": {"latency": 10, "packet_loss": 0.05, "bandwidth": 75},
    },
    "E": {
        "F": {"latency": 12, "packet_loss": 0.01, "bandwidth": 110},
    },
    "F": {},
}

SOURCE = "A"
DESTINATION = "F"

# Q-learning parametreleri
ALPHA = 0.20      # öğrenme oranı
GAMMA = 0.90      # gelecekteki ödülün etkisi
EPSILON = 0.25    # keşif oranı
EPISODES = 1500
MAX_STEPS = 10

Q: Dict[Tuple[str, str], float] = {}


def edge_reward(edge: Dict[str, float]) -> float:
    latency = edge["latency"]
    packet_loss = edge["packet_loss"]
    bandwidth = edge["bandwidth"]
    return (bandwidth / 100.0) - (latency / 10.0) - (packet_loss * 10.0)


def choose_action(state: str) -> str:
    actions = list(graph[state].keys())
    if not actions:
        return ""

    if random.random() < EPSILON:
        return random.choice(actions)

    return max(actions, key=lambda a: Q.get((state, a), 0.0))


def train_q_learning() -> List[float]:
    episode_rewards = []

    for _ in range(EPISODES):
        state = SOURCE
        total_reward = 0.0

        for _step in range(MAX_STEPS):
            if state == DESTINATION:
                break

            action = choose_action(state)
            if not action:
                break

            edge = graph[state][action]
            reward = edge_reward(edge)
            if action == DESTINATION:
                reward += 5.0

            old_q = Q.get((state, action), 0.0)
            next_actions = list(graph[action].keys())
            best_future_q = max([Q.get((action, next_a), 0.0) for next_a in next_actions], default=0.0)

            new_q = old_q + ALPHA * (reward + GAMMA * best_future_q - old_q)
            Q[(state, action)] = new_q

            total_reward += reward
            state = action

        episode_rewards.append(total_reward)

    return episode_rewards


def learned_route() -> List[str]:
    route = [SOURCE]
    current = SOURCE
    visited = set()

    for _ in range(MAX_STEPS):
        if current == DESTINATION:
            break
        if current in visited:
            break
        visited.add(current)

        actions = list(graph[current].keys())
        if not actions:
            break

        next_node = max(actions, key=lambda a: Q.get((current, a), -9999.0))
        route.append(next_node)
        current = next_node

    return route


def dijkstra_latency_route() -> List[str]:
    """Latency değerine göre klasik Dijkstra rotası."""
    pq = [(0.0, SOURCE, [SOURCE])]
    visited = set()

    while pq:
        cost, node, path = heapq.heappop(pq)
        if node == DESTINATION:
            return path
        if node in visited:
            continue
        visited.add(node)

        for neighbor, edge in graph[node].items():
            if neighbor not in visited:
                heapq.heappush(pq, (cost + edge["latency"], neighbor, path + [neighbor]))

    return []


def route_metrics(route: List[str]) -> Dict[str, float]:
    """Bir rotanın toplam QoS metriklerini hesaplar."""
    total_latency = 0.0
    avg_bandwidth_values = []
    success_probability = 1.0

    for i in range(len(route) - 1):
        edge = graph[route[i]][route[i + 1]]
        total_latency += edge["latency"]
        avg_bandwidth_values.append(edge["bandwidth"])
        success_probability *= (1.0 - edge["packet_loss"])

    packet_loss_total = 1.0 - success_probability
    avg_bandwidth = sum(avg_bandwidth_values) / len(avg_bandwidth_values) if avg_bandwidth_values else 0.0

    return {
        "latency": total_latency,
        "packet_loss": packet_loss_total,
        "bandwidth": avg_bandwidth,
    }


def print_results(rl_route: List[str], dij_route: List[str]) -> None:
    print("RL Route      :", " -> ".join(rl_route))
    print("Dijkstra Route:", " -> ".join(dij_route))

    rl_m = route_metrics(rl_route)
    dj_m = route_metrics(dij_route)

    print("\n--- Metrikler ---")
    print(f"RL       | Latency: {rl_m['latency']:.1f} ms | Packet Loss: {rl_m['packet_loss']:.3f} | Avg Bandwidth: {rl_m['bandwidth']:.1f} Mbps")
    print(f"Dijkstra | Latency: {dj_m['latency']:.1f} ms | Packet Loss: {dj_m['packet_loss']:.3f} | Avg Bandwidth: {dj_m['bandwidth']:.1f} Mbps")


def draw_comparison(rl_route: List[str], dij_route: List[str]) -> None:
    if plt is None:
        print("\nmatplotlib kurulu olmadığı için grafik oluşturulmadı.")
        return

    rl_m = route_metrics(rl_route)
    dj_m = route_metrics(dij_route)

    labels = ["Latency (ms)", "Packet Loss x100", "Bandwidth (Mbps)"]
    rl_values = [rl_m["latency"], rl_m["packet_loss"] * 100, rl_m["bandwidth"]]
    dj_values = [dj_m["latency"], dj_m["packet_loss"] * 100, dj_m["bandwidth"]]

    x = range(len(labels))
    width = 0.35

    plt.figure(figsize=(8, 4.5))
    plt.bar([i - width / 2 for i in x], dj_values, width, label="Dijkstra")
    plt.bar([i + width / 2 for i in x], rl_values, width, label="QoS-RL")
    plt.xticks(list(x), labels)
    plt.ylabel("Değer")
    plt.title("Dijkstra ve QoS-RL Routing Karşılaştırması")
    plt.legend()
    plt.tight_layout()
    plt.savefig("qos_rl_comparison.png", dpi=150)
    print("\nGrafik oluşturuldu: qos_rl_comparison.png")


if __name__ == "__main__":
    rewards = train_q_learning()
    rl_route = learned_route()
    dij_route = dijkstra_latency_route()
    print_results(rl_route, dij_route)
    draw_comparison(rl_route, dij_route)

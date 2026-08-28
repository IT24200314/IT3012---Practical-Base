# agent.py
import random
from collections import deque
import heapq


class SearchAgent:
    """
    A Goal-Based / Planning Agent that computes offline action sequences
    using Uninformed Search algorithms (BFS, DFS, UCS).
    """

    def __init__(self):
        self.plan = []
        self.active_algo = 'BFS'  # Options: 'BFS', 'DFS', 'UCS'

    def bfs_search(self, start_pos: tuple, goal_pos: tuple, walls: list, grid_size: tuple):
        """
        Breadth-First Search (BFS) using a FIFO queue (deque.popleft).
        Explores the shallowest nodes first; guaranteed optimal for uniform step costs.
        """
        width, height = grid_size
        wall_set = set(tuple(w) for w in walls)
        queue = deque([(start_pos, [])])
        reached = {start_pos}

        moves = [
            ('Up', (0, 1)),
            ('Down', (0, -1)),
            ('Left', (-1, 0)),
            ('Right', (1, 0))
        ]

        while queue:
            (cx, cy), path = queue.popleft()

            if (cx, cy) == goal_pos:
                return path

            for action, (dx, dy) in moves:
                nx, ny = cx + dx, cy + dy
                neighbor = (nx, ny)

                if 0 <= nx < width and 0 <= ny < height and neighbor not in wall_set and neighbor not in reached:
                    reached.add(neighbor)
                    queue.append((neighbor, path + [action]))

        return None

    def dfs_search(self, start_pos: tuple, goal_pos: tuple, walls: list, grid_size: tuple):
        """
        Depth-First Search (DFS) using a LIFO stack (list.pop).
        Explores the deepest nodes first; non-optimal.
        """
        width, height = grid_size
        wall_set = set(tuple(w) for w in walls)
        stack = [(start_pos, [])]
        reached = {start_pos}

        moves = [
            ('Up', (0, 1)),
            ('Down', (0, -1)),
            ('Left', (-1, 0)),
            ('Right', (1, 0))
        ]

        while stack:
            (cx, cy), path = stack.pop()

            if (cx, cy) == goal_pos:
                return path

            for action, (dx, dy) in moves:
                nx, ny = cx + dx, cy + dy
                neighbor = (nx, ny)

                if 0 <= nx < width and 0 <= ny < height and neighbor not in wall_set and neighbor not in reached:
                    reached.add(neighbor)
                    stack.append((neighbor, path + [action]))

        return None

    def ucs_search(self, start_pos: tuple, goal_pos: tuple, walls: list, grid_size: tuple):
        """
        Uniform-Cost Search (UCS) using a Priority Queue (heapq.heappop).
        Orders nodes by path cost g(n); optimal for arbitrary step costs.
        """
        width, height = grid_size
        wall_set = set(tuple(w) for w in walls)
        # Heap elements: (cost, node, path)
        heap = [(0, start_pos, [])]
        reached = {start_pos: 0}

        moves = [
            ('Up', (0, 1), 1),
            ('Down', (0, -1), 1),
            ('Left', (-1, 0), 1),
            ('Right', (1, 0), 1)
        ]

        while heap:
            cost, (cx, cy), path = heapq.heappop(heap)

            if (cx, cy) == goal_pos:
                return path

            if cost > reached.get((cx, cy), float('inf')):
                continue

            for action, (dx, dy), step_cost in moves:
                nx, ny = cx + dx, cy + dy
                neighbor = (nx, ny)
                new_cost = cost + step_cost

                if 0 <= nx < width and 0 <= ny < height and neighbor not in wall_set:
                    if neighbor not in reached or new_cost < reached[neighbor]:
                        reached[neighbor] = new_cost
                        heapq.heappush(heap, (new_cost, neighbor, path + [action]))

        return None

    def sense_and_act(self, percept: dict) -> str:
        """
        Executes offline generated plans step-by-step or computes a new plan
        to the closest food pellet when the plan is empty.
        """
        if not self.plan:
            start_pos = tuple(percept['agent_pos'])
            all_food = percept.get('all_food', [])

            if not all_food:
                return 'Stay'

            # Find closest food pellet by Manhattan distance
            closest_food = min(
                all_food,
                key=lambda f: abs(f[0] - start_pos[0]) + abs(f[1] - start_pos[1])
            )

            walls = percept.get('walls', [])
            grid_size = percept.get('grid_size', (10, 10))

            if self.active_algo == 'BFS':
                path = self.bfs_search(start_pos, tuple(closest_food), walls, grid_size)
            elif self.active_algo == 'DFS':
                path = self.dfs_search(start_pos, tuple(closest_food), walls, grid_size)
            elif self.active_algo == 'UCS':
                path = self.ucs_search(start_pos, tuple(closest_food), walls, grid_size)
            else:
                path = self.bfs_search(start_pos, tuple(closest_food), walls, grid_size)

            if path:
                self.plan = list(path)
            else:
                self.plan = ['Stay']

        return self.plan.pop(0) if self.plan else 'Stay'


class SimpleReflexAgent:
    """A Simple Reflex Agent using Condition-Action rules (Stateless)."""

    def sense_and_act(self, percept: dict) -> str:
        if percept.get('food_here', False):
            return 'Suck'
        elif percept.get('wall_ahead', False):
            return 'Left'
        else:
            return 'Up'


class ModelBasedAgent:
    """A Model-Based Reflex Agent that maintains internal memory to break loops."""

    def __init__(self):
        self.visited_cells = set()
        self.last_action = None
        self.direction_index = 0
        self.directions = ['Up', 'Right', 'Down', 'Left']

    def sense_and_act(self, percept: dict) -> str:
        wall_ahead = percept.get('wall_ahead', False)
        food_here = percept.get('food_here', False)

        if food_here:
            action = 'Suck'
        elif wall_ahead:
            self.direction_index = (self.direction_index + 1) % len(self.directions)
            action = self.directions[self.direction_index]
        else:
            action = self.directions[self.direction_index]

        self.last_action = action
        return action


class GreedyGridAgent:
    """A simple greedy agent."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        return random.choice(self.actions_pool)
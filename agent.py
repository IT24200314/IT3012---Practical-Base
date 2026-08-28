# agent.py
import math
import random
from collections import deque
import heapq


class SearchAgent:
    """
    An Informed & Uninformed Search Agent supporting BFS, DFS, UCS, and A* Search.
    """

    def __init__(self):
        self.plan = []
        self.active_algo = 'AStar'  # Options: 'AStar', 'BFS', 'DFS', 'UCS'

    def manhattan_distance(self, pos: tuple, goal: tuple) -> int:
        """Calculates Manhattan distance h(n) = |x1 - x2| + |y1 - y2|."""
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def euclidean_distance(self, pos: tuple, goal: tuple) -> float:
        """Calculates straight-line Euclidean distance h(n) = sqrt((x1 - x2)^2 + (y1 - y2)^2)."""
        return math.sqrt((pos[0] - goal[0]) ** 2 + (pos[1] - goal[1]) ** 2)

    def astar_search(self, start_pos: tuple, goal_pos: tuple, walls: list, grid_size: tuple, heuristic_type='manhattan'):
        """
        A* Search algorithm using Priority Queue with f(n) = g(n) + h(n).
        Admissible heuristic guarantees optimal path with minimal expansions.
        """
        width, height = grid_size
        wall_set = set(tuple(w) for w in walls)

        # Select heuristic function
        h_func = self.manhattan_distance if heuristic_type == 'manhattan' else self.euclidean_distance

        h_start = h_func(start_pos, goal_pos)
        # Heap tuple: (f_cost, g_cost, current_pos, path_taken)
        heap = [(h_start, 0, start_pos, [])]
        reached = {start_pos: 0}

        moves = [
            ('Up', (0, 1)),
            ('Down', (0, -1)),
            ('Left', (-1, 0)),
            ('Right', (1, 0))
        ]

        while heap:
            f_cost, g_cost, (cx, cy), path = heapq.heappop(heap)

            if (cx, cy) == goal_pos:
                return path

            if g_cost > reached.get((cx, cy), float('inf')):
                continue

            for action, (dx, dy) in moves:
                nx, ny = cx + dx, cy + dy
                neighbor = (nx, ny)
                new_g = g_cost + 1

                if 0 <= nx < width and 0 <= ny < height and neighbor not in wall_set:
                    if neighbor not in reached or new_g < reached[neighbor]:
                        reached[neighbor] = new_g
                        h_cost = h_func(neighbor, goal_pos)
                        new_f = new_g + h_cost
                        heapq.heappush(heap, (new_f, new_g, neighbor, path + [action]))

        return None

    def bfs_search(self, start_pos: tuple, goal_pos: tuple, walls: list, grid_size: tuple):
        """Breadth-First Search (BFS) using FIFO queue."""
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
        """Depth-First Search (DFS) using LIFO stack."""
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
        """Uniform-Cost Search (UCS) using Priority Queue."""
        width, height = grid_size
        wall_set = set(tuple(w) for w in walls)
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
        """Executes offline generated plans or computes a new path to the closest food item."""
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

            if self.active_algo == 'AStar':
                path = self.astar_search(start_pos, tuple(closest_food), walls, grid_size, 'manhattan')
            elif self.active_algo == 'BFS':
                path = self.bfs_search(start_pos, tuple(closest_food), walls, grid_size)
            elif self.active_algo == 'DFS':
                path = self.dfs_search(start_pos, tuple(closest_food), walls, grid_size)
            elif self.active_algo == 'UCS':
                path = self.ucs_search(start_pos, tuple(closest_food), walls, grid_size)
            else:
                path = self.astar_search(start_pos, tuple(closest_food), walls, grid_size)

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
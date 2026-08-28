# agent.py
import random
from collections import deque


class SimpleReflexAgent:
    """
    A Simple Reflex Agent that operates strictly based on immediate percepts
    using Condition-Action rules (Stateless).
    """

    def sense_and_act(self, percept: dict) -> str:
        # Condition-Action Rules (IF-THEN)
        if percept.get('food_here', False):
            return 'Suck'
        elif percept.get('wall_ahead', False):
            return 'Left'
        else:
            return 'Up'


class ModelBasedAgent:
    """
    A Model-Based Reflex Agent that maintains internal state / memory
    to track visited states and alternate actions to escape loops.
    """

    def __init__(self):
        self.visited_cells = set()
        self.last_action = None
        self.direction_index = 0
        self.directions = ['Up', 'Right', 'Down', 'Left']

    def sense_and_act(self, percept: dict) -> str:
        wall_ahead = percept.get('wall_ahead', False)
        food_here = percept.get('food_here', False)

        # Condition-Action Rules querying internal state
        if food_here:
            action = 'Suck'
        elif wall_ahead:
            # Shift direction in internal model to escape corner/loop
            self.direction_index = (self.direction_index + 1) % len(self.directions)
            action = self.directions[self.direction_index]
        else:
            action = self.directions[self.direction_index]

        self.last_action = action
        return action


class SearchAgent:
    """
    A Problem-Solving Goal-Based Agent implementing Breadth-First Search (BFS)
    to find optimal shortest paths in grid environments.
    """

    def bfs_search(self, start_pos: tuple, goal_pos: tuple, walls: list, grid_size: tuple):
        width, height = grid_size
        wall_set = set(walls)
        queue = deque([(start_pos, [])])
        visited = {start_pos}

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

                if 0 <= nx < width and 0 <= ny < height and neighbor not in wall_set and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [action]))

        return None


class GreedyGridAgent:
    """A simple greedy/fallback agent that wanders to clear the grid."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        return random.choice(self.actions_pool)
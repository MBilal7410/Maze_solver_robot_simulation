import pygame as pg
import os
import heapq
from collections import deque

pg.init()
os.system('cls') #clear the console


window_size = [800, 600]
window = pg.display.set_mode(window_size, pg.SCALED|pg.RESIZABLE) #creating the window 
clock = pg.time.Clock()
font = pg.font.Font(None, 22)

# ====================== SETTINGS ======================
MAZE_FILE = "br2026-rcx-day1.txt"
START_ALGORITHM = "DFS"    # "DFS", "BFS" or "A*" (press 1, 2, 3 while running to switch)
CELL = 30                  # size of one cell in pixels (fixed)
TURN_COST = 2              # used in the evaluation: one 90 degree turn = this many steps (decide later)
MOVE_DELAY = 150           # milliseconds between robot moves (bigger = slower)
FAST_DELAY = 10            # delay while SPACE is held

GRID_COLOR = (128, 128, 128, 128)   # gray, last number = transparency (128/255 = 50%)
WALL_COLOR = (240, 240, 240)
VISITED_COLOR = (25, 35, 60)
START_COLOR = (60, 180, 75)
GOAL_COLOR = (220, 60, 60)
ROBOT_COLOR = (0, 220, 255)
TEXT_COLOR = (230, 230, 230)
PATH_COLORS = {"DFS": (255, 200, 0), "BFS": (255, 130, 0), "A*": (255, 80, 200)}

# Directions: N = up, E = right, S = down, W = left. Their numbers are 0, 1, 2, 3.
# The ORDER is also the order the algorithms try them.
DIR_NAMES = ["N", "E", "S", "W"]
DIR_STEP = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
STEP_TO_HEADING = {(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}


# ====================== MAZE (the real maze, the robot can NOT look at it directly) ======================
def load_maze(filename):
    """Read the ASCII maze file.
    Returns: maze, start, goals
      maze[y][x] = {"N": True/False, "E": ..., "S": ..., "W": ...}   (True = there is a wall)
      start = (x, y), goals = set of (x, y)
    In the file every cell is 4 characters wide and 2 lines tall:
      horizontal wall = '---' between two 'o', vertical wall = '|', 'S' = start, 'G' = goal."""
    with open(filename) as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]
    width = max(len(line) for line in lines)
    lines = [line.ljust(width) for line in lines]      # make all lines the same length
    cols = (width - 1) // 4
    rows = (len(lines) - 1) // 2

    maze = []
    start = None
    goals = set()
    for y in range(rows):
        row = []
        for x in range(cols):
            above = lines[2 * y]            # line above this cell
            middle = lines[2 * y + 1]       # line with the cell itself
            below = lines[2 * y + 2]        # line below this cell
            row.append({
                "N": above[4 * x + 1: 4 * x + 4] == "---",
                "S": below[4 * x + 1: 4 * x + 4] == "---",
                "W": middle[4 * x] == "|",
                "E": middle[4 * x + 4] == "|",
            })
            if middle[4 * x + 2] == "S":
                start = (x, y)
            if middle[4 * x + 2] == "G":
                goals.add((x, y))
        maze.append(row)
    return maze, start, goals


def sense(maze, cell):
    """The robot's ONLY sensor: tells if there is a wall on each of the 4 sides of its own cell."""
    x, y = cell
    return dict(maze[y][x])


def neighbor(cell, direction):
    """The cell next to `cell` in the given direction."""
    dx, dy = DIR_STEP[direction]
    return (cell[0] + dx, cell[1] + dy)


# ====================== ROBOT: DFS EXPLORATION ======================
def new_robot(start):
    """The robot's memory.
    pos     = where it is now
    stack   = the path from start to its current cell (used to backtrack)
    visited = cells it has been to
    known   = what its sensors have told it: known[cell] = wall flags
    trace   = every cell it has stood on, in order (to count steps and turns)
    path    = (DFS only) the path from start to the goal, filled in as soon as the goal is reached"""
    return {"pos": start, "stack": [start], "visited": {start}, "known": {}, "trace": [start], "path": None}


def move_to(robot, cell):
    robot["pos"] = cell
    robot["trace"].append(cell)


def explore_step(robot, maze, goals, stop_at_goal):
    """One move of DFS exploration. Returns False when it is over.
    1) sense the walls of the current cell
    2) if there is an unvisited open neighbor, go there (forward)
    3) otherwise go back one cell (backtrack)
    If stop_at_goal is True, it is over as soon as the robot enters a goal cell, and the stack
    (start -> here) is the path found. If False, it is over when the whole maze is explored."""
    pos = robot["pos"]
    if pos not in robot["known"]:
        robot["known"][pos] = sense(maze, pos)
    walls = robot["known"][pos]

    for d in DIR_NAMES:
        nxt = neighbor(pos, d)
        if not walls[d] and nxt not in robot["visited"]:
            robot["visited"].add(nxt)
            robot["stack"].append(nxt)
            move_to(robot, nxt)
            if stop_at_goal and nxt in goals:
                robot["path"] = list(robot["stack"])   # goal found: this is the path
                return False
            return True

    robot["stack"].pop()                 # dead end: this cell is finished
    if not robot["stack"]:
        return False                     # back at the start and nothing left to explore
    move_to(robot, robot["stack"][-1])   # backtrack to the previous cell
    return True


# ====================== PATH FINDING (on the map the robot learned) ======================
# Every finder takes: known (the robot's map), start, goals. It returns a list of cells, or None.

def find_path_bfs(known, start, goals):
    """Breadth-first search: looks at cells in rings of 1 step, 2 steps, 3 steps...
    It finds the path with the FEWEST STEPS. It does not care about turns."""
    queue = deque([start])
    parent = {start: None}               # parent[cell] = the cell we came from
    while queue:
        cell = queue.popleft()
        if cell in goals:
            path = []
            while cell is not None:      # walk back from the goal to the start
                path.append(cell)
                cell = parent[cell]
            return path[::-1]
        for d in DIR_NAMES:
            nxt = neighbor(cell, d)
            if nxt in known and not known[cell][d] and nxt not in parent:
                parent[nxt] = cell
                queue.append(nxt)
    return None


def turn_amount(heading_a, heading_b):
    """90 degree turns needed to change heading: 0 = same, 1 = left/right, 2 = U-turn."""
    difference = (heading_b - heading_a) % 4
    return min(difference, 4 - difference)


def turn_estimate(cell, heading, goals):
    """A* heuristic h: the fewest turns we would need to reach the nearest goal IF THERE WERE NO WALLS.
    The real answer can only be bigger, so h never overestimates and A* stays correct.
    If the goal is straight ahead we need 0 turns; if it is up/down AND left/right we need at least 1."""
    best = None
    for gx, gy in goals:
        dx, dy = gx - cell[0], gy - cell[1]
        needed = []                      # headings that move us closer to this goal
        if dx > 0: needed.append(1)      # E
        if dx < 0: needed.append(3)      # W
        if dy > 0: needed.append(2)      # S
        if dy < 0: needed.append(0)      # N
        if not needed:
            return 0                     # we are standing on a goal
        estimate = len(needed) - 1       # going in 2 directions needs a turn in between
        if heading is not None:
            estimate += min(turn_amount(heading, n) for n in needed)   # turn to face a useful direction
        if best is None or estimate < best:
            best = estimate
    return best


def find_path_astar(known, start, goals):
    """A* where a straight move costs 0 and a turn costs 1, so it finds the path with the FEWEST TURNS.
    State = (cell, heading), because a turn depends on which way the robot is facing.
    Priority = g + h, where g = turns so far and h = turn_estimate. Ties are broken by fewer steps."""
    counter = 0                                       # keeps heap items comparable
    start_state = (start, None)                       # no heading yet: the first move is free
    best = {start_state: (0, 0)}                      # best[state] = (turns so far, steps so far)
    parent = {start_state: None}
    heap = [(turn_estimate(start, None, goals), 0, counter, start_state)]
    closed = set()
    while heap:
        f, steps, _, state = heapq.heappop(heap)
        if state in closed:
            continue
        closed.add(state)
        cell, heading = state
        if cell in goals:
            path = []
            while state is not None:                  # walk back from the goal to the start
                path.append(state[0])
                state = parent[state]
            return path[::-1]
        g = best[state][0]
        for i, d in enumerate(DIR_NAMES):
            nxt = neighbor(cell, d)
            if known[cell][d] or nxt not in known:
                continue                              # wall, or a cell we know nothing about
            new_state = (nxt, i)
            turns = 0 if heading is None else turn_amount(heading, i)
            new_cost = (g + turns, steps + 1)
            if new_state in closed or (new_state in best and best[new_state] <= new_cost):
                continue
            best[new_state] = new_cost
            parent[new_state] = state
            counter += 1
            f_new = new_cost[0] + turn_estimate(nxt, i, goals)
            heapq.heappush(heap, (f_new, new_cost[1], counter, new_state))
    return None


PATH_FINDERS = {"BFS": find_path_bfs, "A*": find_path_astar}


# ====================== EVALUATION ======================
def count_turns(path):
    """Number of 90 degree turns along a path (a U-turn counts as 2)."""
    turns = 0
    previous = None
    for i in range(1, len(path)):
        step = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        heading = STEP_TO_HEADING[step]
        if previous is not None:
            turns += turn_amount(previous, heading)
        previous = heading
    return turns


def evaluate(path):
    """Steps, turns and total cost of a path. cost = steps + TURN_COST x turns"""
    steps = len(path) - 1
    turns = count_turns(path)
    return {"steps": steps, "turns": turns, "cost": steps + TURN_COST * turns}


# ====================== ONE RUN OF THE SIMULATION ======================
results = {}   # results[algorithm] = (robot moves, path evaluation), filled in when a run finishes


def new_sim(algorithm):
    """Start a fresh run with the given algorithm."""
    return {"algorithm": algorithm, "robot": new_robot(start), "finished": False,
            "path": None, "path_eval": None, "turns_so_far": 0}


def step_sim(sim):
    """One robot move. When the exploring is over, find the path and evaluate it."""
    robot = sim["robot"]
    algorithm = sim["algorithm"]
    stop_at_goal = (algorithm == "DFS")          # DFS stops at the goal, BFS and A* need the whole map
    if explore_step(robot, maze, goals, stop_at_goal):
        sim["turns_so_far"] = count_turns(robot["trace"])
        return

    sim["finished"] = True
    if algorithm == "DFS":
        sim["path"] = robot["path"]
    else:
        sim["path"] = PATH_FINDERS[algorithm](robot["known"], start, goals)
    sim["path_eval"] = evaluate(sim["path"]) if sim["path"] else None
    sim["turns_so_far"] = count_turns(robot["trace"])
    results[algorithm] = (len(robot["trace"]) - 1, sim["path_eval"])
    print_report()


def print_report():
    """Evaluation of every algorithm that has finished (easy to copy into the report)."""
    print("---------- Evaluation ----------")
    print(f"Cost = steps + {TURN_COST} x turns")
    print(f"{'Algorithm':<10}{'Robot moves':>12}{'Path steps':>12}{'Path turns':>12}{'Path cost':>11}")
    for name in ["DFS", "BFS", "A*"]:
        if name in results:
            moves, pe = results[name]
            if pe is None:
                print(f"{name:<10}{moves:>12}   no path found")
            else:
                print(f"{name:<10}{moves:>12}{pe['steps']:>12}{pe['turns']:>12}{pe['cost']:>11}")


# ====================== DRAWING ======================
def make_grid(cols, rows):
    """Draw the grid lines once on a transparent surface and return it."""
    surface = pg.Surface((cols * CELL + 1, rows * CELL + 1), pg.SRCALPHA)
    for col in range(cols + 1):   # vertical lines
        pg.draw.line(surface, GRID_COLOR, (col * CELL, 0), (col * CELL, rows * CELL))
    for row in range(rows + 1):   # horizontal lines
        pg.draw.line(surface, GRID_COLOR, (0, row * CELL), (cols * CELL, row * CELL))
    return surface


def cell_rect(cell, margin=0):
    """Pixel rectangle of a cell on the window."""
    return pg.Rect(GRID_X + cell[0] * CELL + margin, cell[1] * CELL + margin,
                   CELL - 2 * margin, CELL - 2 * margin)


def cell_center(cell):
    return (GRID_X + cell[0] * CELL + CELL // 2, cell[1] * CELL + CELL // 2)


def draw_known_walls(known):
    """Draw only the walls the robot has sensed so far."""
    for (x, y), walls in known.items():
        left, top = GRID_X + x * CELL, y * CELL
        if walls["N"]: pg.draw.line(window, WALL_COLOR, (left, top), (left + CELL, top), 3)
        if walls["S"]: pg.draw.line(window, WALL_COLOR, (left, top + CELL), (left + CELL, top + CELL), 3)
        if walls["W"]: pg.draw.line(window, WALL_COLOR, (left, top), (left, top + CELL), 3)
        if walls["E"]: pg.draw.line(window, WALL_COLOR, (left + CELL, top), (left + CELL, top + CELL), 3)


def draw_text(text, x, y, color=TEXT_COLOR):
    window.blit(font.render(text, True, color), (x, y))


def draw_keys(sim):
    """Left side: which keys do what. The running algorithm is shown in its path color."""
    draw_text("Keys", 12, 12)
    for i, name in enumerate(["DFS", "BFS", "A*"]):
        color = PATH_COLORS[name] if name == sim["algorithm"] else TEXT_COLOR
        draw_text(f"{i + 1} = {name}", 12, 36 + 22 * i, color)
    draw_text("SPACE = fast", 12, 112)


def draw_info(sim):
    """The empty space at the bottom: status and evaluation."""
    robot, algorithm, pe = sim["robot"], sim["algorithm"], sim["path_eval"]
    y0 = ROWS * CELL + 6
    if not sim["finished"]:
        status = f"{algorithm}: searching for the goal..." if algorithm == "DFS" \
            else f"{algorithm}: exploring the whole maze first..."
    elif sim["path"] is not None:
        status = f"{algorithm}: path found!"
    else:
        status = f"{algorithm}: no path to the goal"
    draw_text(status, GRID_X, y0)

    draw_text("Robot movement", GRID_X, y0 + 26)
    draw_text(f"Steps: {len(robot['trace']) - 1}", GRID_X, y0 + 46)
    draw_text(f"Turns: {sim['turns_so_far']}", GRID_X, y0 + 66)
    draw_text(f"Cells visited: {len(robot['visited'])}/{COLS * ROWS}", GRID_X, y0 + 86)

    if pe is not None:
        draw_text(f"Path found ({algorithm})", GRID_X + 240, y0 + 26)
        draw_text(f"Length: {pe['steps']} steps", GRID_X + 240, y0 + 46)
        draw_text(f"Turns: {pe['turns']}", GRID_X + 240, y0 + 66)
        draw_text(f"Cost: {pe['steps']} + {TURN_COST} x {pe['turns']} = {pe['cost']}", GRID_X + 240, y0 + 86)


def draw_everything(grid, sim, start, goals):
    robot = sim["robot"]
    window.fill((0, 0, 0))
    for cell in robot["known"]:                                  # cells the robot has seen
        pg.draw.rect(window, VISITED_COLOR, cell_rect(cell))
    pg.draw.rect(window, START_COLOR, cell_rect(start, 5))
    for goal in goals:
        pg.draw.rect(window, GOAL_COLOR, cell_rect(goal, 5))
    window.blit(grid, (GRID_X, 0))
    draw_known_walls(robot["known"])
    if sim["path"] is not None:                                  # the path found
        pg.draw.lines(window, PATH_COLORS[sim["algorithm"]], False, [cell_center(c) for c in sim["path"]], 4)
    pg.draw.circle(window, ROBOT_COLOR, cell_center(robot["pos"]), CELL // 3)
    draw_keys(sim)
    draw_info(sim)


# ====================== START ======================
maze, start, goals = load_maze(MAZE_FILE)
ROWS, COLS = len(maze), len(maze[0])
GRID_X = (window_size[0] - COLS * CELL) // 2     # grid is centered left to right, at the top

grid = make_grid(COLS, ROWS)                     # build the grid once
KEYS = {pg.K_1: "DFS", pg.K_2: "BFS", pg.K_3: "A*"}
sim = new_sim(START_ALGORITHM)
last_move = 0

run = True
while run: #game loop 
    for event in pg.event.get():
        if event.type == pg.QUIT:
            run = False
        if event.type == pg.KEYDOWN and event.key in KEYS:
            sim = new_sim(KEYS[event.key])       # restart with the chosen algorithm

    if not sim["finished"]:                      # one robot move every MOVE_DELAY milliseconds
        delay = FAST_DELAY if pg.key.get_pressed()[pg.K_SPACE] else MOVE_DELAY
        if pg.time.get_ticks() - last_move >= delay:
            last_move = pg.time.get_ticks()
            step_sim(sim)

    draw_everything(grid, sim, start, goals)
    pg.display.update() #update the display
    clock.tick(60)
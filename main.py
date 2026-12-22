import pygame as pg
import os
import heapq
from collections import deque

# ====================== SETTINGS ======================
STEP_TIME = 0.2   # seconds per straight cell
TURN_TIME = 0.4   # seconds per 90 degree turn
SEARCH_PENALTY = 1 / 10   # share of the search time added to the score (bigger = harsher)
MAZE_FILE = "br2026-rcx-day1.txt"
START_ALGORITHM = "DFS"
CELL = 30
MOVE_DELAY = 150
FAST_DELAY = 10

DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]    # headings 0=N, 1=E, 2=S, 3=W
NAMES = "NESW"


# #################### SEARCH ALGORITHMS ####################
# explore(robot, goals, size) -> next cell during the search (None = give up)
# plan(robot, start, goals)   -> path on the learned map (None = no path)

# ====================== SHARED HELPERS ======================
def neighbor(cell, h):
    return (cell[0] + DIRS[h][0], cell[1] + DIRS[h][1])


def turn_amount(a, b):
    """90 degree turns from heading a to heading b. No heading yet = free."""
    if a is None:
        return 0
    diff = (b - a) % 4
    return min(diff, 4 - diff)


def left_first(heading):
    """Default try order: left, straight, right, back. No heading yet counts as North."""
    h = 0 if heading is None else heading
    return [(h + t) % 4 for t in (-1, 0, 1, 2)]


def move_cost(heading, new_heading):
    return STEP_TIME + turn_amount(heading, new_heading) * TURN_TIME


def is_open(known, cell, h, size):
    """True if there may be a passage. Walls nobody has sensed yet count as open."""
    nxt = neighbor(cell, h)
    if not (0 <= nxt[0] < size[0] and 0 <= nxt[1] < size[1]):
        return False
    if cell in known:
        return not known[cell][NAMES[h]]
    if nxt in known:
        return not known[nxt][NAMES[(h + 2) % 4]]
    return True


def visited_moves(known, cell, heading):
    """(heading, next cell) pairs that stay on visited cells, left first."""
    for h in left_first(heading):
        nxt = neighbor(cell, h)
        if not known[cell][NAMES[h]] and nxt in known:
            yield h, nxt


def cheapest_route(known, start, heading, is_target, cost):
    """Lowest cost route through visited cells; it may end on an unvisited one. Ties go left first.
    cost(heading, new_heading) is the price of one move."""
    count = 0
    heap = [(0, count, start, heading, [start])]
    done = set()
    while heap:
        g, _, cell, h, path = heapq.heappop(heap)
        if is_target(cell):
            return path
        if (cell, h) in done:
            continue
        done.add((cell, h))
        for nh in left_first(h):
            if cell not in known or known[cell][NAMES[nh]]:
                continue
            count += 1
            nxt = neighbor(cell, nh)
            heapq.heappush(heap, (round(g + cost(h, nh), 6), count, nxt, nh, path + [nxt]))
    return None


# ====================== wall_follow ======================
def wall_follow_explore(robot, goals, size):
    """Left-hand rule: try left, straight, right, back."""
    pos = robot["pos"]
    h = robot["heading"] if robot["heading"] is not None else 0
    if (pos, h) in robot["memory"]:
        return None                      # same place, same direction: going in a loop
    robot["memory"].add((pos, h))
    for nh in left_first(h):
        if not robot["known"][pos][NAMES[nh]]:
            return neighbor(pos, nh)
    return None


def erase_loops(route):
    """A driven route with all loops and dead ends cut out."""
    path = []
    for cell in route:
        if cell in path:
            del path[path.index(cell) + 1:]
        else:
            path.append(cell)
    return path


def wall_follow_plan(robot, start, goals):
    path = erase_loops(robot["trace"])
    return path if path[-1] in goals else None


# ====================== DFS ======================
def dfs_explore(robot, goals, size):
    stack, pos = robot["stack"], robot["pos"]
    for h in left_first(robot["heading"]):
        nxt = neighbor(pos, h)
        if not robot["known"][pos][NAMES[h]] and nxt not in robot["known"]:
            stack.append(nxt)
            return nxt
    stack.pop()                          # dead end: backtrack
    return stack[-1] if stack else None


def dfs_plan(robot, start, goals):
    stack, seen = [(start, None, [start])], set()
    while stack:
        cell, heading, path = stack.pop()
        if cell in goals:
            return path
        if cell not in seen:
            seen.add(cell)
            for h, nxt in reversed(list(visited_moves(robot["known"], cell, heading))):
                if nxt not in seen:
                    stack.append((nxt, h, path + [nxt]))
    return None


# ====================== BFS ======================
def bfs_explore(robot, goals, size):
    """Drive to the nearest unvisited cell (fewest steps)."""
    known = robot["known"]
    route = cheapest_route(known, robot["pos"], None, lambda c: c not in known, lambda a, b: 1)
    return route[1] if route else None


def bfs_plan(robot, start, goals):
    """Fewest steps."""
    known = robot["known"]
    queue, parent = deque([(start, None)]), {start: None}
    while queue:
        cell, heading = queue.popleft()
        if cell in goals:
            path = []
            while cell is not None:
                path.append(cell)
                cell = parent[cell]
            return path[::-1]
        for h, nxt in visited_moves(known, cell, heading):
            if nxt not in parent:
                parent[nxt] = cell
                queue.append((nxt, h))
    return None


# ====================== A_star ======================
def a_star_explore(robot, goals, size):
    """Only rule: turning costs extra. So go straight when possible, else left first.
    It does not use the goal position."""
    known = robot["known"]
    route = cheapest_route(known, robot["pos"], robot["heading"], lambda c: c not in known, move_cost)
    return route[1] if route else None


def a_star_plan(robot, start, goals):
    """Least time, including turns."""
    return cheapest_route(robot["known"], start, None,
                          lambda c: c in goals and c in robot["known"], move_cost)


# ====================== floodfill ======================
def floodfill_explore(robot, goals, size):
    """Flood step distances out from the goal, then move downhill. Left wins ties."""
    known, pos = robot["known"], robot["pos"]
    dist = {g: 0 for g in goals}
    queue = deque(goals)
    while queue:
        cell = queue.popleft()
        for h in range(4):
            nxt = neighbor(cell, h)
            if nxt not in dist and is_open(known, cell, h, size):
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    order = left_first(robot["heading"])
    options = [(dist[neighbor(pos, h)], order.index(h), h) for h in order
               if is_open(known, pos, h, size) and neighbor(pos, h) in dist]
    return neighbor(pos, min(options)[2]) if options else None


# ====================== turnaware_floodfill ======================
def turnaware_floodfill_explore(robot, goals, size):
    """Flood TIME out from the goal over (cell, heading), so turns cost extra."""
    known, pos = robot["known"], robot["pos"]
    value = {(g, h): 0 for g in goals for h in range(4)}
    heap = [(0, g, h) for g, h in value]
    heapq.heapify(heap)
    while heap:
        v, cell, arrive = heapq.heappop(heap)
        if v > value[(cell, arrive)]:
            continue
        back = (arrive + 2) % 4
        if not is_open(known, cell, back, size):
            continue
        prev = neighbor(cell, back)
        if prev in goals:
            continue
        for h in range(4):
            new = v + move_cost(h, arrive)
            if new < value.get((prev, h), float("inf")):
                value[(prev, h)] = new
                heapq.heappush(heap, (new, prev, h))
    order = left_first(robot["heading"])
    options = [(round(move_cost(robot["heading"], h) + value[(neighbor(pos, h), h)], 6), order.index(h), h)
               for h in order
               if is_open(known, pos, h, size) and (neighbor(pos, h), h) in value]
    return neighbor(pos, min(options)[2]) if options else None


# ====================== floodfill_return ======================
def floodfill_return_explore(robot, goals, size):
    """Floodfill to the centre, then floodfill back to the start, leaving the found path as soon as possible."""
    known, pos = robot["known"], robot["pos"]
    if robot["found"] is None:
        if pos not in goals:
            return floodfill_explore(robot, goals, size)
        robot["found"] = bfs_plan(robot, robot["trace"][0], goals)
    start, found = robot["trace"][0], robot["found"]
    if pos == start:
        return None                                       # round trip finished
    if robot["first"] is None:
        robot["first"] = set(known)                       # cells seen on the way to the centre
    if pos not in robot["first"]:
        robot["left_path"] = True                         # reached new ground

    if not robot["left_path"] and pos not in goals:
        # first turn off the path that leads to an unexplored cell (without using the path again)
        queue, seen = deque(), {pos}
        for h in left_first(robot["heading"]):
            nxt = neighbor(pos, h)
            if is_open(known, pos, h, size) and nxt not in found and nxt not in goals:
                queue.append((nxt, nxt))                  # (cell, first step towards it)
                seen.add(nxt)
        while queue:
            cell, step = queue.popleft()
            if cell not in robot["first"]:
                return step
            for h in range(4):
                nxt = neighbor(cell, h)
                if nxt not in seen and nxt not in found and nxt not in goals and is_open(known, cell, h, size):
                    seen.add(nxt)
                    queue.append((nxt, step))

    if pos in found and (not robot["left_path"] or pos not in goals):
        return found[found.index(pos) - 1]                # no turn here yet, or met the path again
    return floodfill_explore(robot, {start}, size)


# name: (explore, plan)
ALGORITHMS = {
    "wall_follow": (wall_follow_explore, wall_follow_plan),
    "DFS": (dfs_explore, dfs_plan),
    "BFS": (bfs_explore, bfs_plan),
    "A_star": (a_star_explore, a_star_plan),
    "floodfill": (floodfill_explore, bfs_plan),                        # final path: fewest steps
    "turnaware_floodfill": (turnaware_floodfill_explore, a_star_plan),  # final path: least time
    "floodfill_return": (floodfill_return_explore, a_star_plan),       # searches both ways
}


# ====================== MAZE (the robot can NOT look at it directly) ======================
def load_maze(filename):
    """Read the ASCII maze file. Returns maze, start, goals.
    Each cell is 4 characters wide and 2 lines tall: '---' and '|' are walls, 'S' start, 'G' goal."""
    with open(filename) as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]
    width = max(len(line) for line in lines)
    lines = [line.ljust(width) for line in lines]
    maze, start, goals = [], None, set()
    for y in range((len(lines) - 1) // 2):
        row = []
        for x in range((width - 1) // 4):
            above, middle, below = lines[2 * y], lines[2 * y + 1], lines[2 * y + 2]
            row.append({"N": above[4 * x + 1: 4 * x + 4] == "---",
                        "S": below[4 * x + 1: 4 * x + 4] == "---",
                        "W": middle[4 * x] == "|",
                        "E": middle[4 * x + 4] == "|"})
            if middle[4 * x + 2] == "S":
                start = (x, y)
            if middle[4 * x + 2] == "G":
                goals.add((x, y))
        maze.append(row)
    return maze, start, goals


# ====================== SIMULATION ======================
def sense(cell):
    """The robot's ONLY sensor: the 4 walls of its own cell."""
    return dict(maze[cell[1]][cell[0]])


def new_sim(name):
    robot = {"pos": start, "heading": None, "known": {start: sense(start)},
             "trace": [start], "stack": [start], "memory": set(), "found": None, "first": None, "left_path": False}
    return {"algorithm": name, "robot": robot, "phase": "exploring", "path": None,
            "path_eval": None, "return_route": [], "paths": [], "search_time": None, "points": 0}


def move_to(robot, cell):
    step = (cell[0] - robot["pos"][0], cell[1] - robot["pos"][1])
    robot["heading"] = DIRS.index(step)
    robot["pos"] = cell
    robot["trace"].append(cell)
    robot["known"][cell] = sense(cell)


def evaluate(path):
    """Steps, turns and time of a list of cells."""
    heading, turns = None, 0
    for a, b in zip(path, path[1:]):
        new = DIRS.index((b[0] - a[0], b[1] - a[1]))
        turns += turn_amount(heading, new)
        heading = new
    steps = len(path) - 1
    return {"steps": steps, "turns": turns, "time": steps * STEP_TIME + turns * TURN_TIME}


def give_points(path_eval, search_time):
    """More points = better. cost = path time + SEARCH_PENALTY x search time."""
    if path_eval is None:
        return 0
    cost = path_eval["time"] + SEARCH_PENALTY * search_time
    return 1000 / cost if cost > 0 else 0


def finish(sim):
    sim["phase"] = "finished"
    results[sim["algorithm"]] = {"search": sim["search_time"], "path": sim["path_eval"],
                                 "points": sim["points"]}


def end_of_search(sim):
    robot = sim["robot"]
    explore, plan = ALGORITHMS[sim["algorithm"]]
    sim["search_time"] = evaluate(robot["trace"])["time"]
    sim["path"] = plan(robot, start, goals)
    if robot["found"]:                                    # floodfill_return: keep both found paths
        arrived = robot["trace"].index(robot["found"][-1])
        sim["paths"] = [robot["found"], erase_loops(robot["trace"][arrived:])[::-1]]
    if sim["path"]:
        sim["path_eval"] = evaluate(sim["path"])
        sim["return_route"] = sim["path"][::-1][1:]
        # the robot may stand on a different goal cell than the one the path ends on
        if robot["pos"] == start:                   # already home
            sim["return_route"] = []
        elif robot["pos"] != sim["path"][-1]:
            sim["return_route"] = robot["trace"][::-1][1:]
    sim["points"] = give_points(sim["path_eval"], sim["search_time"])
    if sim["return_route"]:
        sim["phase"] = "returning"
    else:
        finish(sim)


def step_sim(sim):
    robot = sim["robot"]
    if sim["phase"] == "exploring":
        explore, plan = ALGORITHMS[sim["algorithm"]]
        nxt = explore(robot, goals, (COLS, ROWS))
        if nxt is not None:
            move_to(robot, nxt)
        if nxt is None or (nxt in goals and sim["algorithm"] != "floodfill_return"):
            end_of_search(sim)
    elif sim["phase"] == "returning":
        move_to(robot, sim["return_route"].pop(0))
        if not sim["return_route"]:
            finish(sim)


def ranking():
    return sorted(results.items(), key=lambda item: -item[1]["points"])


def run_all():
    """Run every algorithm instantly (no animation) and print the ranking."""
    for name in ALGORITHMS:
        sim = new_sim(name)
        while sim["phase"] != "finished":
            step_sim(sim)
    print(f"\n{'Algorithm':<21}{'Search':>9}{'Path time':>11}{'Steps':>7}{'Turns':>7}{'Points':>9}")
    for name, r in ranking():
        p = r["path"]
        if p is None:
            print(f"{name:<21}{r['search']:>8.2f}s   no path found")
        else:
            print(f"{name:<21}{r['search']:>8.2f}s{p['time']:>10.2f}s{p['steps']:>7}{p['turns']:>7}{r['points']:>9.1f}")


# ====================== DRAWING ======================
def cell_rect(cell, margin=0):
    return pg.Rect(GRID_X + cell[0] * CELL + margin, cell[1] * CELL + margin,
                   CELL - 2 * margin, CELL - 2 * margin)


def draw_text(text, x, y, color=(230, 230, 230)):
    window.blit(font.render(text, True, color), (x, y))


def draw_everything(sim):
    robot = sim["robot"]
    window.fill((0, 0, 0))
    for cell in robot["known"]:
        pg.draw.rect(window, (25, 35, 60), cell_rect(cell))
    pg.draw.rect(window, (60, 180, 75), cell_rect(start, 5))
    for goal in goals:
        pg.draw.rect(window, (220, 60, 60), cell_rect(goal, 5))
    for x in range(COLS):
        for y in range(ROWS):
            pg.draw.rect(window, (60, 60, 60), cell_rect((x, y)), 1)
    for cell, walls in robot["known"].items():          # only walls the robot has sensed
        r = cell_rect(cell)
        for side, a, b in (("N", r.topleft, r.topright), ("S", r.bottomleft, r.bottomright),
                           ("W", r.topleft, r.bottomleft), ("E", r.topright, r.bottomright)):
            if walls[side]:
                pg.draw.line(window, (240, 240, 240), a, b, 3)
    lines = list(zip(sim["paths"], ((255, 200, 0), (255, 80, 200)), (9, 6)))   # first way, way back
    if not lines and robot["found"]:
        lines = [(robot["found"], (255, 200, 0), 9)]
    if sim["path"]:
        lines.append((sim["path"], (0, 255, 80), 3))                          # best path: green
    for path, color, width in lines:
        if len(path) > 1:
            pg.draw.lines(window, color, False, [cell_rect(c).center for c in path], width)
    pg.draw.circle(window, (0, 220, 255), cell_rect(robot["pos"]).center, CELL // 3)

    for i, name in enumerate(ALGORITHMS):               # keys
        color = (255, 200, 0) if name == sim["algorithm"] else (230, 230, 230)
        draw_text(f"{i + 1} {name}", 4, 12 + 22 * i, color)
    draw_text("R = run all", 4, 176)
    draw_text("SPACE = fast", 4, 198)

    right = GRID_X + COLS * CELL + 8                    # ranking
    draw_text("Points", right, 12)
    for i, (name, r) in enumerate(ranking()):
        draw_text(f"{i + 1}. {name}", right, 36 + 40 * i)
        draw_text(f"    {r['points']:.1f}", right, 54 + 40 * i)

    y = ROWS * CELL + 8                                 # status
    draw_text(f"{sim['algorithm']}: {sim['phase']}", GRID_X, y)
    now = sim["search_time"] if sim["search_time"] is not None else evaluate(robot["trace"])["time"]
    draw_text(f"Search time: {now:.2f} s", GRID_X, y + 22)
    p = sim["path_eval"]
    if p:
        draw_text(f"Path: {p['steps']} steps, {p['turns']} turns, {p['time']:.2f} s", GRID_X, y + 44)
        draw_text(f"Points: {sim['points']:.1f}", GRID_X, y + 66)
    elif sim["phase"] == "finished":
        draw_text("No path found: 0 points", GRID_X, y + 44)
    if sim["paths"]:
        first, back = (evaluate(path)["time"] for path in sim["paths"])
        draw_text(f"yellow: first path {first:.2f} s", GRID_X, y + 88, (255, 200, 0))
        draw_text(f"pink: way back {back:.2f} s", GRID_X + 240, y + 88, (255, 80, 200))


def draw_table():
    """Full screen results of run all."""
    window.fill((0, 0, 0))
    columns = (40, 80, 300, 420, 530, 610, 690)
    for x, title in zip(columns, ("#", "Algorithm", "Search", "Path time", "Steps", "Turns", "Points")):
        draw_text(title, x, 40, (255, 200, 0))
    for i, (name, r) in enumerate(ranking()):
        p = r["path"]
        values = (i + 1, name, f"{r['search']:.2f} s", f"{p['time']:.2f} s" if p else "no path",
                  p["steps"] if p else "-", p["turns"] if p else "-", f"{r['points']:.1f}")
        for x, value in zip(columns, values):
            draw_text(str(value), x, 70 + 26 * i)
    draw_text("Press any key to go back", 40, 90 + 26 * len(results))


# ====================== START ======================
pg.init()
os.system('cls' if os.name == 'nt' else 'clear')
window = pg.display.set_mode((800, 600), pg.SCALED | pg.RESIZABLE)
clock = pg.time.Clock()
font = pg.font.Font(None, 22)

maze, start, goals = load_maze(MAZE_FILE)
ROWS, COLS = len(maze), len(maze[0])
GRID_X = (800 - COLS * CELL) // 2
results = {}
names = list(ALGORITHMS)
sim = new_sim(START_ALGORITHM)
last_move = 0
show_table = False

run = True
while run:
    for event in pg.event.get():
        if event.type == pg.QUIT:
            run = False
        if event.type == pg.KEYDOWN:
            if show_table:
                show_table = False
            elif pg.K_1 <= event.key < pg.K_1 + len(names):
                sim = new_sim(names[event.key - pg.K_1])
            elif event.key == pg.K_r:
                run_all()
                show_table = True
    if not show_table and sim["phase"] != "finished":
        delay = FAST_DELAY if pg.key.get_pressed()[pg.K_SPACE] else MOVE_DELAY
        if pg.time.get_ticks() - last_move >= delay:
            last_move = pg.time.get_ticks()
            step_sim(sim)
    if show_table:
        draw_table()
    else:
        draw_everything(sim)
    pg.display.update()
    clock.tick(60)
pg.quit()
# Turn-Aware Maze Solving with a Wall-Sensing Robot

AI-211 course project (GIK Institute, Fall 2026, Section C2), AI track.

A pygame simulation of a maze robot that can only sense whether there is a wall on each of its
four sides. It explores the maze, builds its own map, and finds a path to the goal using
different search algorithms. Turning takes more time than going straight, so the best path is
not always the shortest one.

## Algorithms
- **DFS**: the robot searches depth-first and stops as soon as it reaches the goal.
- **BFS**: the robot explores the whole maze first, then BFS finds the path with the fewest steps.
- **A\***: same full exploration, then A* (straight move = 0, turn = 1, state = cell + heading) finds the path with the fewest turns.

## Requirements
- Python 3.9+
- pygame (`pip install -r requirements.txt`)

## How to run
```
pip install -r requirements.txt
python main.py
```
Keep `br2026-rcx-day1.txt` in the same folder as `main.py`.

Controls: `1` = DFS, `2` = BFS, `3` = A*, hold `SPACE` for fast mode.
Settings (maze file, move speed, turn cost) are at the top of `main.py`.

## Data
`br2026-rcx-day1.txt` is a 16x16 maze in the ASCII micromouse format
(`o---o` = wall, `|` = wall, `S` = start, `G` = goal).
Source: TODO add the link/source of the maze file here.

## Results (turn cost = 2 steps)
| Algorithm | Robot moves | Path steps | Path turns | Path cost |
|---|---|---|---|---|
| DFS | 442 | 42 | 21 | 84 |
| BFS | 510 | 32 | 19 | 70 |
| A*  | 510 | 32 | 19 | 70 |

## Authors
- Muhammad Bilal Akram (2025497)
- Muhammad Abdullah Ijaz (2025436)

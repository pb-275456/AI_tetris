import random

import numpy as np


class TetrisEnv:
    # standardowe klocki (ksztalt)
    pieces = {  # noqa: RUF012
        "I": [[1, 1, 1, 1]],
        "O": [[1, 1], [1, 1]],
        "T": [[0, 1, 0], [1, 1, 1]],
        "S": [[0, 1, 1], [1, 1, 0]],
        "Z": [[1, 1, 0], [0, 1, 1]],
        "J": [[1, 0, 0], [1, 1, 1]],
        "L": [[0, 0, 1], [1, 1, 1]],
    }

    def __init__(self, width=10, height=20, seed=None):
        # (0,0) -> lewy gorny rog
        self.width = width
        self.height = height
        self.num_features = 4  # [zbite_linie, dziury, nierownosc, wysokosc]
        self.rng = random.Random(seed)
        self.current_piece_name = None
        self.board = []
        self.bag = []

        # wygenerowanie unikalnych rotacji dla każdego klocka
        self.rotations = {}
        for name, shape in self.pieces.items():
            self.rotations[name] = self.generate_unique_rotations(shape)

        self.reset()

    def generate_unique_rotations(self, shape):
        unique = []
        curr = shape
        for _ in range(4):
            if curr not in unique:
                unique.append(curr)
            # obracamy maciez o 90 w prawo
            curr = [list(row) for row in zip(*curr[::-1])]
        return unique

    # wrzucamy wszystkie klocki i je tasujemy
    def refill_bag(self):
        bag = list(self.pieces.keys())
        self.rng.shuffle(bag)
        self.bag.extend(bag)

    # bierzemy klocek z puli i jak sie skoncza to uzupelniamy na nowo (unika opcji wylosowania ciagle tego samego elementu)
    def spawn_piece(self):
        if len(self.bag) <= 2:
            self.refill_bag()
        self.current_piece_name = self.bag.pop(0)

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self.board = [[0] * self.width for _ in range(self.height)]
        self.bag = []
        self.score = 0
        self.lines_cleared_total = 0
        self.pieces_placed = 0
        self.game_over = False
        self.spawn_piece()
        return self.get_next_states()

    def check_collision(self, board, piece, offset_x, offset_y):
        for py, row in enumerate(piece):
            for px, cell in enumerate(row):
                if cell:
                    bx = offset_x + px
                    by = offset_y + py
                    if (
                        bx < 0 or bx >= self.width or by >= self.height
                    ):  # czy nie jestesmy poza plansza
                        return True
                    if by >= 0 and board[by][bx]:  # czy nie jest zajete pole
                        return True
        return False

    def place_and_clear(self, piece, offset_x, offset_y):
        # kopiujemy plansze, do sprawdzania opcji ruchow
        new_board = [row[:] for row in self.board]
        for py, row in enumerate(piece):
            for px, cell in enumerate(row):
                if cell:
                    new_board[offset_y + py][offset_x + px] = 1

        # usuwamy pelna linie
        remaining_rows = [row for row in new_board if not all(row)]
        lines_cleared = self.height - len(remaining_rows)
        for _ in range(lines_cleared):
            remaining_rows.insert(0, [0] * self.width)

        return (
            remaining_rows,
            lines_cleared,
        )  # zwracamy pozostale pola i ile lini usunelismy

    def get_next_states(self):
        # generujemy wszystkie mozliwe pozycje klocka
        states = {}
        piece_rotations = self.rotations[self.current_piece_name]  # ty: ignore[invalid-argument-type]

        for rot_idx, piece in enumerate(piece_rotations):  # dla kazdej rotacji
            piece_width = len(piece[0])
            for x in range(
                self.width - piece_width + 1
            ):  # sprawdzamy wszystkie mozliwe x
                # klocek koliduje już na samej górze
                if self.check_collision(self.board, piece, x, 0):
                    continue

                # zrzucamy klocek maksymalnie w dół
                y = 0
                while not self.check_collision(self.board, piece, x, y + 1):
                    y += 1

                resulting_board, lines_cleared = self.place_and_clear(piece, x, y)
                features = self.extract_features(resulting_board, lines_cleared)
                states[(rot_idx, x)] = features

        return states

    def extract_features(self, board, lines_cleared):
        # wyliczamy cechy planszy recznie, dla DQN
        heights = [0] * self.width
        holes = 0

        for col in range(self.width):
            block_found = False
            for row in range(self.height):
                if board[row][col]:
                    if not block_found:
                        # kolejne wysokosci
                        heights[col] = self.height - row
                        block_found = True
                elif block_found:
                    # wyliczmy dziury
                    holes += 1

        total_height = sum(heights)
        bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(self.width - 1))

        return np.array(
            [lines_cleared, holes, bumpiness, total_height], dtype=np.float32
        )

    def step(self, action):
        # wykonujemy akcje - rotacja plus polozenie x
        rot_idx, x = action
        piece = self.rotations[self.current_piece_name][rot_idx]  # ty: ignore[invalid-argument-type]

        # od razu mamy kolizje (na gorze planszy)
        if self.check_collision(self.board, piece, x, 0):
            self.game_over = True
            return -5.0, True

        # sprawdzamy jak "schodzi" na dół
        y = 0
        while not self.check_collision(self.board, piece, x, y + 1):
            y += 1

        # ustawiamy klocek juz na prawdziwej
        self.board, lines_cleared = self.place_and_clear(piece, x, y)
        self.lines_cleared_total += lines_cleared
        self.pieces_placed += 1

        # definicja nagrody
        # +1 za przetrwanie ruchu + kwadratowa premia za zbite linie
        reward = 1.0 + (lines_cleared**2) * self.width
        self.score += reward

        # losowanie klocka i sprawdzenie czy sie miesci
        self.spawn_piece()
        if len(self.get_next_states()) == 0:
            self.game_over = True
            reward -= 5.0

        return reward, self.game_over

    def render(self):
        # podgląd planszy
        print("+" + "-" * self.width + "+")
        for row in self.board:
            print("|" + "".join("#" if cell else " " for cell in row) + "|")
        print("+" + "-" * self.width + "+")
        print(f"Linie: {self.lines_cleared_total} | Klocki: {self.pieces_placed}")


import time


# szybki test, czy to dziala
def test_visual(delay=0.3):
    env = TetrisEnv(seed=42)
    next_states = env.reset()
    done = False

    while not done:
        # bierzemy losowa pozycje
        action = random.choice(list(next_states.keys()))
        chosen_features = next_states[action]

        reward, done = env.step(action)

        # rysujemy kolejne plansze
        print("\033[H\033[J", end="")
        env.render()
        print(f"Wybrana akcja (rotacja, x): {action}")
        print(f"Cechy [linie, dziury, nierówność, wysokość]: {chosen_features}")
        print(f"Otrzymana nagroda: {reward}")

        if not done:
            next_states = env.get_next_states()
            time.sleep(delay)

    print("\nKONIEC GRY (Game Over)!")


def test_weights(num_games=5):
    env = TetrisEnv(seed=42)
    # bierzemy reczne wagi
    weights = np.array([10.0, -5.0, -1.0, -0.5], dtype=np.float32)

    for game in range(1, num_games + 1):
        next_states = env.reset()
        done = False

        while not done:
            best_action = max(
                next_states.keys(),
                key=lambda act: np.dot(next_states[act], weights),
            )
            _, done = env.step(best_action)
            if not done:
                next_states = env.get_next_states()

        print(
            f"Gra {game}: Zbite linie = {env.lines_cleared_total} | Ułożone klocki = {env.pieces_placed}"
        )


# test_heuristic_sanity_check()
# test_visual_random(delay=0.2)

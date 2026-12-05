import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk

from backtracking import solve_backtracking
from genetic import solve_genetic
from memetic import solve_memetic
from models import Cage, Puzzle
from validation import validate_puzzle


# Settings (change the delays here if the animation feels too fast or too slow)

BACKTRACKING_DELAY_MS = 15
EVOLUTION_REFRESH_MS = 30

TIMER_REFRESH_MS = 100
IDLE_POLL_MS = 10


EVENT_QUEUE_LIMIT = 50000

CANVAS_SIZE = 440
CANVAS_PADDING = 10

PUZZLES_PATH = Path(__file__).resolve().parent / "data" / "puzzles.json"
MANUAL_SIZES = ("3", "4", "5", "6", "7", "8", "9")
OPERATIONS = ("+", "-", "*", "/")
OPERATION_SYMBOLS = {"+": "+", "-": "-", "*": "\u00d7", "/": "\u00f7"} 

ALGORITHMS = {
    "Backtracking": solve_backtracking,
    "Genetic Algorithm": solve_genetic,
    "Memetic Algorithm": solve_memetic,
}

# Colors .
# Teal / Amber / Terracotta used only as cell backgrounds.

NAVY = "#243B53"
IVORY = "#F4F1E8"
TEAL = "#168C83"
AMBER = "#E7B65C"
TERRACOTTA = "#D66A5C"
WHITE = "#FFFFFF"
SLATE = "#526477"
BORDER = "#D8D4CA"

TEAL_TINT = "#CDE8E5"
AMBER_TINT = "#F7E6BF"
TERRACOTTA_TINT = "#F3D0CB"

STATUS_COLORS = { 
    "Ready": (SLATE, WHITE),
    "Running": (AMBER, NAVY),
    "Solved": (TEAL, WHITE),
    "Failed": (TERRACOTTA, WHITE),
}

# The information rows shown for each algorithm
GENERATION_ROWS = [
    ("generation", "Generation"),
    ("best_fitness", "Best fitness"),
    ("average_fitness", "Average fitness"),
    ("best_generation", "Best generation"),
]
INFO_ROWS = {
    "Backtracking": [
        ("event", "Last event"),
        ("cell", "Cell"),
        ("value", "Value"),
        ("depth", "Filled cells"),
        (None, "Events shown so far"),
        ("assign", "Assignments"),
        ("conflict", "Dead ends"),
        ("backtrack", "Backtracks"),
    ],
    "Genetic Algorithm": GENERATION_ROWS,
    "Memetic Algorithm": GENERATION_ROWS + [
        (None, "Last local search"),
        ("ls_generation", "Generation"),
        ("ls_before", "Fitness before"),
        ("ls_after", "Fitness after"),
        ("ls_steps", "Steps"),
    ],
}

BOARD_HINTS = {
    "Backtracking": "The board shows the grid after every real step of the search.",
    "Genetic Algorithm": "The board shows the best individual of each generation.",
    "Memetic Algorithm": ("The board shows the best individual of each generation; "
                          "after local search it shows the improved individual."),
}


# Functions that do not need the window

def load_ready_puzzles(path=PUZZLES_PATH):
    """Read data/puzzles.json. Returns a list of (display name, Puzzle)."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    puzzles = []
    for puzzle_data in data["puzzles"]:
        cages = [
            Cage(
                target=cage_data["target"],
                operation=cage_data["operation"],
                cells=[tuple(cell) for cell in cage_data["cells"]],  # JSON lists -> tuples
            )
            for cage_data in puzzle_data["cages"]
        ]
        name = puzzle_data.get("name", puzzle_data["id"])
        puzzles.append((name, Puzzle(size=puzzle_data["size"], cages=cages)))
    return puzzles


def run_solver(solver, puzzle, events):
    """Worker thread: run the algorithm and put everything into the queue.

    This function must never touch a Tkinter widget.
    """
    try:
        result = solver(puzzle, on_progress=lambda event: events.put(("progress", event)))
        events.put(("done", result))
    except Exception as error:   # show the error in the window instead of hanging
        events.put(("error", f"{type(error).__name__}: {error}"))


def pick_font_family(root):
    """Use Segoe UI or Arial when the computer has them."""
    available = set(tkfont.families(root))
    for name in ("Segoe UI", "Arial", "Helvetica", "DejaVu Sans"):
        if name in available:
            return name
    return "Helvetica"


# The application window

class KenKenApp:

    def __init__(self, root):
        self.root = root
        root.title("KenKen  Puzzle Solver")
        root.configure(bg=IVORY)
        root.resizable(False, False)
        self.font = pick_font_family(root)

        # Puzzles
        self.ready_puzzles = [] 
        self.manual_cages = [] 
        self.selected_cells = set() 

        # What the board shows now
        self.board_size = 4
        self.board_cages = []
        self.grid = None 
        self.highlight = None
        self.solved_view = False
        self.cell_size = 1
        self.board_left = 0

        # State of one run
        self.running = False
        self.run_id = 0 
        self.events = None
        self.run_start = 0.0
        self.run_puzzle = None
        self.run_algorithm = None
        self.counts = {}
        self.last_generation_grid = None
        self.info_values = {}

        # Tk variables
        self.mode_var = tk.StringVar(value="ready")
        self.puzzle_var = tk.StringVar()
        self.algorithm_var = tk.StringVar(value="Backtracking")
        self.size_var = tk.StringVar(value="4")
        self.operation_var = tk.StringVar(value="+")
        self.target_var = tk.StringVar()
        self.timer_var = tk.StringVar(value="0.0 s")

        self._setup_style()
        self._build_header()
        self._build_controls()
        self._build_main_area()

        self._load_puzzles_into_window()
        self._on_algorithm_changed()
        self._on_mode_changed()

    # Building the window

    def _setup_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam") 
        family = self.font

        style.configure("TCombobox", fieldbackground=WHITE, background=IVORY,
                        foreground=NAVY, arrowcolor=NAVY, bordercolor=BORDER,
                        padding=4, font=(family, 10))
        style.map("TCombobox", fieldbackground=[("disabled", IVORY), ("readonly", WHITE)],
                  foreground=[("disabled", SLATE)])
        style.configure("TEntry", fieldbackground=WHITE, foreground=NAVY,
                        bordercolor=BORDER, padding=4)
        style.configure("TRadiobutton", background=IVORY, foreground=NAVY, font=(family, 10))
        style.map("TRadiobutton", background=[("active", IVORY)],
                  foreground=[("disabled", SLATE)])
        style.configure("Start.TButton", background=TEAL, foreground=WHITE,
                        font=(family, 11, "bold"), padding=(26, 8), borderwidth=0,
                        focusthickness=0, relief="flat")
        style.map("Start.TButton", background=[("disabled", BORDER), ("active", "#0F6F68")],
                  foreground=[("disabled", SLATE)])
        style.configure("Tool.TButton", background=WHITE, foreground=NAVY,
                        font=(family, 10), padding=(10, 5), bordercolor=BORDER,
                        focusthickness=0)
        style.map("Tool.TButton", background=[("disabled", IVORY), ("active", IVORY)],
                  foreground=[("disabled", SLATE)])

    def _build_header(self):
        header = tk.Frame(self.root, bg=NAVY)
        header.pack(fill="x")

        tk.Label(header, text="KenKen Studio", bg=NAVY, fg=IVORY,
                 font=(self.font, 20, "bold")).pack(side="left", padx=(20, 10), pady=8)
        tk.Label(header, text=" Puzzle Solver", bg=NAVY, fg=BORDER,
                 font=(self.font, 11)).pack(side="left", pady=(8, 0))

        self.status_label = tk.Label(header, text="Ready", font=(self.font, 11, "bold"),
                                     padx=18, pady=5)
        self.status_label.pack(side="right", padx=20)
        self._set_status("Ready")

    def _build_controls(self):
        bar = tk.Frame(self.root, bg=IVORY)
        bar.pack(fill="x", padx=20, pady=(8, 2))

        # --- puzzle choice
        self._small_title(bar, "PUZZLE").grid(row=0, column=0, columnspan=3, sticky="w")
        self.ready_radio = ttk.Radiobutton(bar, text="Ready puzzle", value="ready",
                                           variable=self.mode_var, command=self._on_mode_changed)
        self.ready_radio.grid(row=1, column=0, sticky="w")
        self.puzzle_combo = ttk.Combobox(bar, textvariable=self.puzzle_var, state="readonly",
                                         width=28, font=(self.font, 10))
        self.puzzle_combo.grid(row=1, column=1, sticky="w", padx=(8, 14))
        self.puzzle_combo.bind("<<ComboboxSelected>>", lambda event: self._on_puzzle_selected())
        self.manual_radio = ttk.Radiobutton(bar, text="Manual puzzle", value="manual",
                                            variable=self.mode_var, command=self._on_mode_changed)
        self.manual_radio.grid(row=1, column=2, sticky="w")

        # --- algorithm choice and Start
        self._small_title(bar, "ALGORITHM").grid(row=0, column=3, sticky="w", padx=(36, 0))
        self.algorithm_combo = ttk.Combobox(bar, textvariable=self.algorithm_var,
                                            values=list(ALGORITHMS), state="readonly",
                                            width=19, font=(self.font, 10))
        self.algorithm_combo.grid(row=1, column=3, sticky="w", padx=(36, 0))
        self.algorithm_combo.bind("<<ComboboxSelected>>", lambda event: self._on_algorithm_changed())
        self.start_button = ttk.Button(bar, text="Start", style="Start.TButton",
                                       command=self._on_start)
        self.start_button.grid(row=1, column=4, sticky="w", padx=(12, 0))

        # --- timer
        bar.columnconfigure(5, weight=1)
        self._small_title(bar, "TIMER").grid(row=0, column=6, sticky="e")
        tk.Label(bar, textvariable=self.timer_var, bg=IVORY, fg=NAVY,
                 font=(self.font, 22, "bold")).grid(row=1, column=6, sticky="e")

    def _build_main_area(self):
        main = tk.Frame(self.root, bg=IVORY)
        main.pack(fill="both", padx=20, pady=(4, 14))

        # --- column 1: the board
        board_box = tk.Frame(main, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        board_box.pack(side="left", anchor="n")
        self.canvas = tk.Canvas(board_box, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg=IVORY, highlightthickness=0)
        self.canvas.pack(padx=10, pady=10)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.caption_label = tk.Label(board_box, text="", bg=WHITE, fg=SLATE,
                                      font=(self.font, 10), wraplength=CANVAS_SIZE,
                                      justify="left", anchor="w", height=3)
        self.caption_label.pack(fill="x", padx=12, pady=(0, 6))

        # --- column 2: the puzzle (also holds the manual builder)
        puzzle_column = tk.Frame(main, bg=IVORY)
        puzzle_column.pack(side="left", anchor="n", padx=(14, 0))
        puzzle_box, puzzle_body, _ = self._make_section(puzzle_column, "PUZZLE")
        puzzle_box.pack(fill="x")
        self.puzzle_info_label = tk.Label(puzzle_body, text="", bg=WHITE, fg=NAVY,
                                          font=(self.font, 10, "bold"), anchor="w",
                                          wraplength=290, justify="left", width=34)
        self.puzzle_info_label.grid(row=0, column=0, sticky="w")
        self._build_manual_builder(puzzle_body)
        self.notice_label = tk.Label(puzzle_body, text="", bg=WHITE, fg=SLATE,
                                     font=(self.font, 9), anchor="w", wraplength=290,
                                     justify="left")
        self.notice_label.grid(row=2, column=0, sticky="w", pady=(4, 0))

        # --- column 3: execution information and the final result
        output_column = tk.Frame(main, bg=IVORY)
        output_column.pack(side="left", anchor="n", padx=(14, 0))

        execution_box, self.info_frame, self.execution_title = self._make_section(
            output_column, "EXECUTION")
        execution_box.pack(fill="x")

        result_box, result_body, _ = self._make_section(output_column, "RESULT")
        result_box.pack(fill="x", pady=(10, 0))
        self.result_values = {}
        result_body.columnconfigure(0, minsize=112)
        for row, (key, label) in enumerate((("status", "Status"), ("time", "Algorithm time"),
                                            ("message", "Message"),
                                            ("statistics", "Statistics"))):
            tk.Label(result_body, text=label, bg=WHITE, fg=SLATE, font=(self.font, 10),
                     anchor="nw").grid(row=row, column=0, sticky="nw", pady=1)
            value = tk.Label(result_body, text="-", bg=WHITE, fg=NAVY,
                             font=(self.font, 10, "bold"), anchor="w", justify="left",
                             wraplength=185)
            value.grid(row=row, column=1, sticky="w", padx=(10, 0), pady=1)
            self.result_values[key] = value
        tk.Label(result_body,
                 text="The live timer may include the time spent showing the animation, "
                      "so it is not a benchmark. Algorithm time is measured by the "
                      "algorithm itself.",
                 bg=WHITE, fg=SLATE, font=(self.font, 8), anchor="w",
                 wraplength=300, justify="left").grid(row=4, column=0, columnspan=2,
                                                      sticky="w", pady=(4, 0))

    def _build_manual_builder(self, parent):
        """The small form used to build a puzzle by hand (shown only in manual mode)."""
        self.builder = tk.Frame(parent, bg=WHITE)
        self.builder.grid(row=1, column=0, sticky="w", pady=(6, 0))

        tk.Label(self.builder, text="Click cells to select them, then add them as one cage.",
                 bg=WHITE, fg=SLATE, font=(self.font, 9), wraplength=290,
                 justify="left", anchor="w").grid(row=0, column=0, columnspan=4, sticky="w")

        tk.Label(self.builder, text="Grid size", bg=WHITE, fg=SLATE,
                 font=(self.font, 10)).grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.size_combo = ttk.Combobox(self.builder, textvariable=self.size_var,
                                       values=MANUAL_SIZES, state="readonly", width=4,
                                       font=(self.font, 10))
        self.size_combo.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(6, 0))
        self.size_combo.bind("<<ComboboxSelected>>", lambda event: self._on_manual_size_changed())

        tk.Label(self.builder, text="Operation", bg=WHITE, fg=SLATE,
                 font=(self.font, 10)).grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.operation_combo = ttk.Combobox(self.builder, textvariable=self.operation_var,
                                            values=OPERATIONS, state="readonly", width=4,
                                            font=(self.font, 10))
        self.operation_combo.grid(row=2, column=1, sticky="w", padx=(8, 0), pady=(6, 0))
        tk.Label(self.builder, text="Target", bg=WHITE, fg=SLATE,
                 font=(self.font, 10)).grid(row=2, column=2, sticky="w", padx=(14, 0), pady=(6, 0))
        self.target_entry = ttk.Entry(self.builder, textvariable=self.target_var, width=7,
                                      font=(self.font, 10))
        self.target_entry.grid(row=2, column=3, sticky="w", padx=(8, 0), pady=(6, 0))

        buttons = tk.Frame(self.builder, bg=WHITE)
        buttons.grid(row=3, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.add_button = ttk.Button(buttons, text="Add Cage", style="Tool.TButton",
                                     command=self._on_add_cage)
        self.add_button.pack(side="left")
        self.remove_button = ttk.Button(buttons, text="Remove Last Cage", style="Tool.TButton",
                                        command=self._on_remove_last_cage)
        self.remove_button.pack(side="left", padx=(8, 0))

    def _small_title(self, parent, text):
        return tk.Label(parent, text=text, bg=IVORY, fg=SLATE, font=(self.font, 9, "bold"))

    def _make_section(self, parent, title):
        """A white box with a small title. Returns (box, body frame, title label)."""
        box = tk.Frame(parent, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        title_label = tk.Label(box, text=title, bg=WHITE, fg=SLATE,
                               font=(self.font, 9, "bold"), anchor="w")
        title_label.pack(fill="x", padx=12, pady=(8, 2))
        body = tk.Frame(box, bg=WHITE)
        body.pack(fill="x", padx=12, pady=(0, 10))
        return box, body, title_label

    # Small helpers for status, notices and enabling / disabling controls

    def _set_status(self, name):
        background, foreground = STATUS_COLORS[name]
        self.status_label.configure(text=name, bg=background, fg=foreground)

    def _notice(self, text, error=False):
        self.notice_label.configure(text=text, fg=TERRACOTTA if error else SLATE)

    def _set_caption(self, text):
        self.caption_label.configure(text=text)

    def _set_controls_enabled(self, enabled):
        normal = "normal" if enabled else "disabled"
        readonly = "readonly" if enabled else "disabled"
        for widget in (self.ready_radio, self.manual_radio, self.start_button,
                       self.add_button, self.remove_button, self.target_entry):
            widget.configure(state=normal)
        for widget in (self.algorithm_combo, self.size_combo, self.operation_combo):
            widget.configure(state=readonly)
        self._update_puzzle_combo_state()

    def _update_puzzle_combo_state(self):
        usable = (not self.running) and self.mode_var.get() == "ready"
        self.puzzle_combo.configure(state="readonly" if usable else "disabled")

    # Choosing a puzzle

    def _load_puzzles_into_window(self):
        try:
            self.ready_puzzles = load_ready_puzzles()
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.ready_puzzles = []
            self._notice(f"Could not load {PUZZLES_PATH.name}: {error}", error=True)

        names = [name for name, _ in self.ready_puzzles]
        self.puzzle_combo.configure(values=names)
        if names:
            self.puzzle_var.set(names[0])

    def _selected_ready_puzzle(self):
        for name, puzzle in self.ready_puzzles:
            if name == self.puzzle_var.get():
                return puzzle
        return None

    def _on_mode_changed(self):
        if self.mode_var.get() == "manual":
            self.builder.grid()
        else:
            self.builder.grid_remove()
        self._update_puzzle_combo_state()
        self._show_chosen_puzzle()

    def _on_puzzle_selected(self):
        self._show_chosen_puzzle()

    def _on_manual_size_changed(self):
        self.manual_cages = []
        self.selected_cells = set()
        self._show_chosen_puzzle()

    def _show_chosen_puzzle(self):
        """Reset the window to 'Ready' and draw the puzzle that is chosen now."""
        self._reset_view()

        if self.mode_var.get() == "manual":
            self.board_size = int(self.size_var.get())
            self.board_cages = self.manual_cages
            covered = sum(len(cage.cells) for cage in self.manual_cages)
            self.puzzle_info_label.configure(
                text=f"Manual puzzle - {self.board_size}x{self.board_size} grid, "
                     f"{len(self.manual_cages)} cages, {covered} of {self.board_size ** 2} cells covered")
            self._notice("Select the cells of one cage, choose the operation, "
                         "type the target, then press Add Cage.")
        else:
            puzzle = self._selected_ready_puzzle()
            if puzzle is None:
                self.board_size, self.board_cages = 4, []
                self.puzzle_info_label.configure(text="No ready puzzle is available.")
            else:
                self.board_size, self.board_cages = puzzle.size, puzzle.cages
                self.puzzle_info_label.configure(
                    text=f"{self.puzzle_var.get()} - {puzzle.size}x{puzzle.size} grid, "
                         f"{len(puzzle.cages)} cages")
                self._notice("")
        self._draw_board()

    def _reset_view(self):
        """Clear everything that belongs to a previous run."""
        self.grid = None
        self.highlight = None
        self.solved_view = False
        self.last_generation_grid = None
        self._set_status("Ready")
        self.timer_var.set("0.0 s")
        self._clear_result()
        self._build_info_panel(self.algorithm_var.get())
        self._set_caption(BOARD_HINTS[self.algorithm_var.get()])

    def _on_algorithm_changed(self):
        self._reset_view()
        self._draw_board()

    # Manual puzzle builder

    def _on_canvas_click(self, event):
        if self.running or self.mode_var.get() != "manual":
            return

        column = (event.x - self.board_left) // self.cell_size
        row = (event.y - self.board_left) // self.cell_size
        if not (0 <= row < self.board_size and 0 <= column < self.board_size):
            return

        cell = (row, column)
        if any(cell in cage.cells for cage in self.manual_cages):
            self._notice(f"Cell (row {row + 1}, column {column + 1}) already belongs to a cage.",
                         error=True)
            return

        if cell in self.selected_cells:
            self.selected_cells.remove(cell)
        else:
            self.selected_cells.add(cell)
        self._notice(f"{len(self.selected_cells)} cell(s) selected.")
        self._draw_board()

    def _on_add_cage(self):
        if self.running:
            return
        if not self.selected_cells:
            self._notice("Select at least one cell first.", error=True)
            return

        try:
            target = int(self.target_var.get().strip())
        except ValueError:
            self._notice("The target must be a whole number.", error=True)
            return

        cage = Cage(target=target, operation=self.operation_var.get(),
                    cells=sorted(self.selected_cells))
        is_valid, message = self._check_new_cage(cage)
        if not is_valid:
            self._notice(f"Cannot add this cage: {message}", error=True)
            return

        self.manual_cages.append(cage)
        self.selected_cells = set()
        self.target_var.set("")
        self._show_chosen_puzzle()
        self._notice(f"Cage added ({target}{OPERATION_SYMBOLS[cage.operation]}).")

    def _check_new_cage(self, new_cage):
        """Ask validate_puzzle() whether the new cage is correct.

        validate_puzzle() wants a complete puzzle, so every cell that has no cage yet
        gets a temporary single-cell cage. These temporary cages are valid and are
        never added to the real puzzle; they only let validate_puzzle() check the new cage.
        """
        size = int(self.size_var.get())
        cages = self.manual_cages + [new_cage]
        covered = {cell for cage in cages for cell in cage.cells}
        temporary = [
            Cage(1, "+", [(row, column)])
            for row in range(size) for column in range(size)
            if (row, column) not in covered
        ]
        return validate_puzzle(Puzzle(size=size, cages=cages + temporary))

    def _on_remove_last_cage(self):
        if self.running:
            return
        if not self.manual_cages:
            self._notice("There is no cage to remove.", error=True)
            return
        self.manual_cages.pop()
        self.selected_cells = set()
        self._show_chosen_puzzle()
        self._notice("Last cage removed.")

    # Drawing the board (Canvas)

    def _draw_board(self):
        canvas = self.canvas
        canvas.delete("all")

        size = self.board_size
        cell = (CANVAS_SIZE - 2 * CANVAS_PADDING) // size
        left = (CANVAS_SIZE - cell * size) // 2      # the board is centered in the canvas
        self.cell_size, self.board_left = cell, left

        # owner[(row, column)] = index of the cage that contains the cell
        owner = {}
        for index, cage in enumerate(self.board_cages):
            for row, column in cage.cells:
                owner[(row, column)] = index

        def owner_at(row, column):
            if 0 <= row < size and 0 <= column < size:
                return owner.get((row, column)) 
            return "outside"

        manual = self.mode_var.get() == "manual" and not self.running
        number_size = max(10, int(cell * 0.36))

        # 1. cell backgrounds and numbers
        for row in range(size):
            for column in range(size):
                x0, y0 = left + column * cell, left + row * cell
                value = self.grid[row][column] if self.grid else None
                fill = WHITE
                number_color, number_style = NAVY, "bold"

                if self.solved_view:
                    fill = TEAL_TINT
                elif manual and (row, column) in self.selected_cells:
                    fill = TEAL_TINT
                elif manual and (row, column) not in owner:
                    fill = IVORY                    # not in any cage yet

                shown_text = "" if value is None else str(value)
                if self.highlight and self.highlight["cell"] == (row, column):
                    kind = self.highlight["kind"]
                    if kind == "assign":
                        fill, number_color = TEAL_TINT, TEAL
                    elif kind == "conflict":
                        fill, number_color, shown_text = TERRACOTTA_TINT, TERRACOTTA, "\u00d7"
                    elif kind == "backtrack":        # show the value that was just removed
                        fill, number_color = TERRACOTTA_TINT, TERRACOTTA
                        shown_text = str(self.highlight["value"])
                        number_style = "bold overstrike"

                canvas.create_rectangle(x0, y0, x0 + cell, y0 + cell, fill=fill, outline="")
                if shown_text:
                    canvas.create_text(x0 + cell * 0.54, y0 + cell * 0.60, text=shown_text,
                                       fill=number_color,
                                       font=(self.font, number_size, *number_style.split()))

        # 2. thin lines between all cells
        for index in range(1, size):
            canvas.create_line(left, left + index * cell, left + size * cell,
                               left + index * cell, fill=SLATE, width=1)
            canvas.create_line(left + index * cell, left, left + index * cell,
                               left + size * cell, fill=SLATE, width=1)

        # 3. thick lines wherever two different cages (or the outside) meet.
        #    Taken from the real Cage.cells, so L-shaped and other cages are correct.
        for row in range(size):
            for index in range(size + 1): 
                if owner_at(row, index - 1) != owner_at(row, index):
                    x = left + index * cell
                    canvas.create_line(x, left + row * cell, x, left + (row + 1) * cell,
                                       fill=NAVY, width=3, capstyle="projecting",
                                       tags=("cage_border",))
        for column in range(size):
            for index in range(size + 1): 
                if owner_at(index - 1, column) != owner_at(index, column):
                    y = left + index * cell
                    canvas.create_line(left + column * cell, y, left + (column + 1) * cell, y,
                                       fill=NAVY, width=3, capstyle="projecting",
                                       tags=("cage_border",))

        # 4. outline of the current cell
        if self.highlight:
            row, column = self.highlight["cell"]
            x0, y0 = left + column * cell, left + row * cell
            canvas.create_rectangle(x0 + 3, y0 + 3, x0 + cell - 3, y0 + cell - 3,
                                    outline=AMBER, width=3)

        # 5. target + operation in the top-left cell of every cage
        #    (smallest row first, then smallest column: not simply cells[0])
        label_size = max(8, cell // 6)
        for cage in self.board_cages:
            row, column = min(cage.cells)
            symbol = OPERATION_SYMBOLS.get(cage.operation, cage.operation)
            canvas.create_text(left + column * cell + 5, left + row * cell + 3,
                               text=f"{cage.target}{symbol}", anchor="nw", fill=NAVY,
                               font=(self.font, label_size, "bold"), tags=("cage_label",))

    # Execution information panel

    def _build_info_panel(self, algorithm):
        """Create the rows that belong to the chosen algorithm (and only those)."""
        for child in self.info_frame.winfo_children():
            child.destroy()
        self.execution_title.configure(text=f"EXECUTION - {algorithm.upper()}")
        self.info_values = {}
        self.counts = {"assign": 0, "conflict": 0, "backtrack": 0}
        self.info_frame.columnconfigure(0, minsize=112)   # same column width as the Result section

        for row, (key, label) in enumerate(INFO_ROWS[algorithm]):
            if key is None:
                tk.Label(self.info_frame, text=label, bg=WHITE, fg=SLATE,
                         font=(self.font, 9, "bold"), anchor="w").grid(
                             row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))
                continue
            tk.Label(self.info_frame, text=label, bg=WHITE, fg=SLATE, font=(self.font, 10),
                     anchor="w").grid(row=row, column=0, sticky="w", pady=1)
            value = tk.Label(self.info_frame, text="-", bg=WHITE, fg=NAVY,
                             font=(self.font, 10, "bold"), anchor="w")
            value.grid(row=row, column=1, sticky="w", padx=(10, 0), pady=1)
            self.info_values[key] = value

    def _set_info(self, key, text, color=NAVY):
        if key in self.info_values:
            self.info_values[key].configure(text=text, fg=color)

    def _clear_result(self):
        for label in self.result_values.values():
            label.configure(text="-", fg=NAVY)

    # Running an algorithm

    def _puzzle_to_solve(self):
        """Return the puzzle to solve, or None (after showing why it cannot be solved)."""
        if self.mode_var.get() == "manual":
            puzzle = Puzzle(size=int(self.size_var.get()), cages=list(self.manual_cages))
        else:
            puzzle = self._selected_ready_puzzle()
            if puzzle is None:
                self._notice("Choose a ready puzzle first.", error=True)
                return None

        is_valid, message = validate_puzzle(puzzle)
        if not is_valid:
            self._notice(f"This puzzle cannot be solved yet: {message}", error=True)
            return None
        return puzzle

    def _on_start(self):
        if self.running:
            return
        puzzle = self._puzzle_to_solve()
        if puzzle is None:
            return

        algorithm = self.algorithm_var.get()
        self._reset_view()
        self.selected_cells = set()
        self._notice("")
        self.board_size, self.board_cages = puzzle.size, puzzle.cages

        self.run_id += 1
        run_id = self.run_id
        self.running = True
        self.run_puzzle, self.run_algorithm = puzzle, algorithm
        self._set_status("Running")
        self._set_controls_enabled(False)
        self._set_caption("Starting the algorithm...")
        self._draw_board()

        self.events = queue.Queue(maxsize=EVENT_QUEUE_LIMIT)
        worker = threading.Thread(target=run_solver,
                                  args=(ALGORITHMS[algorithm], puzzle, self.events),
                                  daemon=True)
        self.run_start = time.perf_counter()
        try:
            worker.start()
        except RuntimeError as error:    # for example: the system cannot create a new thread
            self._fail_run(f"Could not start the algorithm: {error}")
            return

        self._update_timer(run_id)
        self._poll_events(run_id)

    def _update_timer(self, run_id):
        if not self.running or run_id != self.run_id:
            return
        self.timer_var.set(f"{time.perf_counter() - self.run_start:.1f} s")
        self.root.after(TIMER_REFRESH_MS, self._update_timer, run_id)

    def _poll_events(self, run_id):
        """Read the queue (in the main thread) and schedule the next read."""
        if not self.running or run_id != self.run_id:
            return    # an old callback of a finished run
        try:
            if self.run_algorithm == "Backtracking":
                delay = self._poll_backtracking()
            else:
                delay = self._poll_evolution()
        except Exception as error:    # a bug while showing something must not freeze the window
            self._fail_run(f"Display error: {type(error).__name__}: {error}")
            return

        if self.running:
            self.root.after(delay, self._poll_events, run_id)

    def _poll_backtracking(self):
        """Backtracking: show ONE event, in order, then wait. No event is skipped."""
        try:
            kind, payload = self.events.get_nowait()
        except queue.Empty:
            return IDLE_POLL_MS

        if kind == "progress":
            self._show_event(payload)
            return BACKTRACKING_DELAY_MS
        self._handle_end_message(kind, payload)
        return 0

    def _poll_evolution(self):
        """GA / MA: take everything that has arrived and show only the newest state.

        Every generation event already contains the full state of the search
        (best grid and all numbers), so skipping the older ones loses nothing.
        The newest event of each type is shown in the order in which they arrived.
        solution_found and the final result are never skipped.
        """
        newest = {}               # event type -> (arrival number, newest event of that type)
        end_message = None
        arrival = 0
        while end_message is None:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                arrival += 1
                newest[payload.event_type] = (arrival, payload)
            else:
                end_message = (kind, payload)    # "done" or "error": always the last message

        for _, event in sorted(newest.values(), key=lambda pair: pair[0]):
            self._show_event(event)
        if end_message is not None:
            self._handle_end_message(*end_message)
        return EVOLUTION_REFRESH_MS

    def _handle_end_message(self, kind, payload):
        if kind == "done":
            self._finish_run(payload)
        else:
            self._fail_run(payload)

    # Showing one real progress event

    def _show_event(self, event):
        kind = event.event_type
        if kind in ("assign", "conflict", "backtrack"):
            self._show_backtracking_event(event)
        elif kind == "generation":
            self._show_generation_event(event)
        elif kind == "local_search":
            self._show_local_search_event(event)
        elif kind == "solution_found":
            self.grid, self.highlight, self.solved_view = event.grid, None, True
            self._set_caption("Solution found: this grid passed validate_solution().")
            self._draw_board()

    def _show_backtracking_event(self, event):
        kind, details = event.event_type, event.details
        row, column = details["row"], details["column"]
        value = details.get("value")                 # a conflict event has no value
        where = f"row {row + 1}, column {column + 1}"

        self.counts[kind] += 1
        self.grid = event.grid
        self.highlight = {"cell": (row, column), "kind": kind, "value": value}

        if kind == "assign":
            title, color = "ASSIGN", TEAL
            caption = f"ASSIGN: {value} was placed at {where}."
        elif kind == "conflict":
            title, color = "CONFLICT (dead end)", TERRACOTTA
            caption = f"CONFLICT: {where} has no valid value, so the search must go back."
        else:
            title, color = "BACKTRACK", TERRACOTTA
            caption = f"BACKTRACK: {value} was removed from {where}."

        self._set_info("event", title, color)
        self._set_info("cell", where)
        self._set_info("value", "-" if value is None else str(value))
        self._set_info("depth", f"{details['depth']} of {self.board_size ** 2}")
        for name in ("assign", "conflict", "backtrack"):
            self._set_info(name, str(self.counts[name]))
        self._set_caption(caption)
        self._draw_board()

    def _show_generation_event(self, event):
        details = event.details
        self.grid, self.highlight, self.solved_view = event.grid, None, False
        self.last_generation_grid = event.grid

        self._set_info("generation", str(details["generation"]))
        self._set_info("best_fitness", f"{details['best_fitness']}   (0 = solution)")
        self._set_info("average_fitness", f"{details['average_fitness']:.2f}")
        self._set_info("best_generation", str(details["best_generation"]))
        self._set_caption(f"Generation {details['generation']}: the board shows the best "
                          f"individual of this generation.")
        self._draw_board()

    def _show_local_search_event(self, event):
        details = event.details
        self.grid, self.highlight, self.solved_view = event.grid, None, False

        self._set_info("ls_generation", str(details["generation"]))
        self._set_info("ls_before", str(details["fitness_before"]))
        self._set_info("ls_after", str(details["fitness_after"]), TEAL)
        self._set_info("ls_steps", str(details["steps"]))
        self._set_caption(
            f"LOCAL SEARCH: this is the individual that was improved "
            f"(fitness {details['fitness_before']} -> {details['fitness_after']}, "
            f"{details['steps']} step(s)). It is not necessarily the best of the population.")
        self._draw_board()

    # End of a run

    def _end_run(self):
        """Common end of every run (success, failure or error): buttons come back first."""
        self.running = False
        self.timer_var.set(f"{time.perf_counter() - self.run_start:.1f} s")
        self._set_controls_enabled(True)
        self.highlight = None

    def _finish_run(self, result):
        self._end_run()

        if result.solved:
            self.grid, self.solved_view = result.grid, True
            self._set_status("Solved")
            self._set_caption("Valid solution (checked with validate_solution()).")
            status_text = "Solved - a valid solution was found"
        else:
            self.solved_view = False
            self._set_status("Failed")
            status_text = "No solution found within the run limits"
            if self.last_generation_grid is not None:     # GA / MA: keep the best attempt
                self.grid = self.last_generation_grid
                self._set_caption("Best attempt found by the search. It is NOT a valid "
                                  "solution.")
            else:
                self.grid = None
                self._set_caption("The search ended without a solution.")

        self.result_values["status"].configure(
            text=status_text, fg=TEAL if result.solved else TERRACOTTA)
        self.result_values["time"].configure(text=f"{result.elapsed_time:.4f} s")
        self.result_values["message"].configure(text=result.message)
        self.result_values["statistics"].configure(
            text="\n".join(f"{key.replace('_', ' ')}: {value}"
                           for key, value in result.statistics.items()) or "-")
        self._draw_board()

    def _fail_run(self, error_text):
        self._end_run()
        self._set_status("Failed")
        self._set_caption("The algorithm stopped because of an error.")
        self.result_values["status"].configure(text="Error while running", fg=TERRACOTTA)
        self.result_values["message"].configure(text=error_text)
        self._draw_board()


def run():
    """Open the KenKen Studio window."""
    root = tk.Tk()
    root.state("zoomed")
    KenKenApp(root)
    root.mainloop()
"""Contain a LogManager for handling multiple loggers and a LogKMC class tailored for KMC-specific logging configured with the LOGGING_CONFIG dictionary.

It also contains custom handlers/formatters for diverse console and file output
"""

import os
import sys
import time
import logging
import logging.config
import subprocess
from typing import Any, TextIO
from enum import Enum
import re
from .config import Config


class LogManager:
    """Manage the configuration and usage of multiple standard Python loggers.

    It is setup via dictionary configuration and provides convenience
    methods for sending messagers to specific loggers.

    Attributes
    ----------
    config_dict (dict[str, Any], optional):
        Configuration dictionary for loggers in the format expected by logging.config.dictConfig.
        No configuration is applied if None.

    """

    def __init__(self, config_dict: dict[str, Any] | None = None) -> None:
        self._logger = {}  # Stores logger instances by name
        # Configure loggers
        if config_dict is not None:
            self.configure_from_dict(config_dict)

    def configure_from_dict(self, config_dict: dict[str, Any]) -> None:
        """Configure logger instances from a dictionary.

        Parameters
        ----------
        config_dict : dict[str, Any]
            Dictionary with the loggers settings.

        Raises
        ------
        Exception
            If loggers configuration fails.

        """
        try:
            logging.config.dictConfig(config_dict)
            # Retrieve and store configured loggers
            for logger_name in config_dict.get("loggers", {}):
                self._logger[logger_name] = logging.getLogger(logger_name)

        except Exception as e:
            raise Exception("Unable to setup loggers from dictionary") from e

    def _get_active_logger(self, logger_name: str) -> logging.Logger:
        """Retrieve a logger instance by its name.

        Parameters
        ----------
        logger_name : str
            Logger name.

        Returns
        -------
        logging.Logger
            The requested logger instance.

        Raises
        ------
        Exception
            ValueError: If the logger name is not configured within this LogManager.

        """
        if logger_name not in self._logger:
            raise ValueError(f"Logger '{logger_name}' is not configured.")
        else:
            logger = self._logger.get(logger_name)

        return logger

    def debug(self, logger_name: str, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log a message with level DEBUG using the specified logger.

        This is a convenience method that wraps the underlying `logging.Logger.debug()` call.
        Refer to `logging.Logger.debug()` documentation for `*args` and `**kwargs` usage.

        Parameters
        ----------
        logger_name : str
            Logger name.
        msg : str
            Log message.
        *args : Any
            Positional arguments forwarded to the logger.
        **kwargs : Any
            Keyword arguments forwarded to the logger.

        """
        self._get_active_logger(logger_name).debug(msg, *args, **kwargs)

    def info(self, logger_name: str, msg: str, *args: Any, **kwargs: Any) -> None:
        """Similar to `debug()`, but for the INFO level."""
        self._get_active_logger(logger_name).info(msg, *args, **kwargs)

    def warning(self, logger_name: str, msg: str, *args: Any, **kwargs: Any) -> None:
        """Similar to `debug()`, but for the WARNING level."""
        self._get_active_logger(logger_name).warning(msg, *args, **kwargs)

    def error(self, logger_name: str, msg: str, *args: Any, **kwargs: Any) -> None:
        """Similar to `debug()`, but for the ERROR level."""
        self._get_active_logger(logger_name).error(msg, *args, **kwargs)

    def critical(self, logger_name: str, msg: str, *args: Any, **kwargs: Any) -> None:
        """Similar to `debug()`, but for the CRITICAL level."""
        self._get_active_logger(logger_name).critical(msg, *args, **kwargs)


class Colors(Enum):
    """An enumeration of ANSI escape codes for common text colors and styles.

    Access the color string using the .value attribute (e.g., Colors.RED.value).
    """

    RESET = "\x1b[0m"
    BOLD = "\x1b[1m"
    WHITE = "\x1b[37m"
    RED = "\x1b[31m"
    GREEN = "\x1b[32m"
    YELLOW = "\x1b[33m"
    BLUE = "\x1b[34m"


class CustomFormatter(logging.Formatter):
    """Custom Formatter to display different style messages depending on their level."""

    def format(self, record: logging.LogRecord) -> str:
        """Format dynamically log records based on their severity level.

        For INFO and DEBUG level records, only the log message is displayed.
        For other levels (WARNING, ERROR, CRITICAL), the level name is
        included, formatted in red for easy visibility, followed by the message.

        Parameters
        ----------
        record : logging.LogRecord
            The log record to be formatted.

        Returns
        -------
        str
            The formatted message.

        """
        if record.levelno == logging.INFO or record.levelno == logging.DEBUG:
            self._style._fmt = "%(message)s"
        else:
            self._style._fmt = (
                f"{Colors.RED.value}%(levelname)-1s{Colors.RESET.value} : %(message)s"
            )
        return super().format(record)


class ProgressHandler(logging.StreamHandler):
    """A custom logging handler for displaying single-line, dynamic updates in the console.

    It uses a carriage return to overwrite the previous line.

    Attributes
    ----------
    stream : sys.stdout, optional
        The output stream, defaults to sys.stdout.

    """

    def __init__(self, stream: TextIO = sys.stdout) -> None:
        super().__init__(stream)

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record, overwriting the current console line.

        Parameters
        ----------
        record : logging.LogRecord
            The record to emit.

        """
        try:
            msg = self.format(record)
            self.stream.write("\r" + msg)
            self.stream.flush()
        except Exception:
            self.handleError(record)


ANSI_ESCAPE_PATTERN = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


class AnsiStrippingFormatter(CustomFormatter):
    """Custom Formatter to remove Ansi caracter.

    Used when logging a colored message in the stdout and a file.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format log records to remove Ansi caracters.

        Parameters
        ----------
        record : logging.LogRecord
            The log record to be fromatted.

        Returns
        -------
        str
            The formatted message.

        """
        formatted_message = super().format(record)
        clean_message = ANSI_ESCAPE_PATTERN.sub("", formatted_message)
        clean_message = clean_message.replace("\r", "")
        return clean_message


LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default_formatter": {
            "()": CustomFormatter,
        },
        "file_formatter": {
            "()": AnsiStrippingFormatter,
        },
    },
    "handlers": {
        "log_file": {
            "class": "logging.FileHandler",
            "formatter": "file_formatter",
            "level": "DEBUG",
            "filename": "pykmc.log",
            "mode": "a",
        },
        "console_output_handler": {
            "class": "logging.StreamHandler",
            "formatter": "default_formatter",
            "level": "DEBUG",
            "stream": "ext://sys.stdout",
        },
        "general_output_file": {
            "class": "logging.FileHandler",
            "formatter": "file_formatter",
            "level": "DEBUG",
            "filename": "pykmc.out",
            "mode": "a",
        },
        "step_informations": {
            "class": "logging.FileHandler",
            "formatter": "file_formatter",
            "level": "DEBUG",
            "filename": "pykmc.info",
            "mode": "a",
        },
        "events_output": {
            "class": "logging.FileHandler",
            "formatter": "file_formatter",
            "level": "DEBUG",
            "filename": "pykmc.events",
            "mode": "a",
        },
        "progress_bar_handler": {
            "class": "pykmc.log.ProgressHandler",
            "formatter": "default_formatter",
            "level": "INFO",
            "stream": "ext://sys.stdout",
        },
    },
    "loggers": {
        "log": {
            "handlers": ["log_file", "console_output_handler"],
            "propagate": False,
        },
        "output": {
            "handlers": ["general_output_file"],
        },
        "info": {"handlers": ["step_informations"]},
        "events": {"handlers": ["events_output"]},
        "progress": {
            # "handlers": ["log_file", "progress_bar_handler"],
            "handlers": ["progress_bar_handler"],
        },
    },
}


def _get_n_cpus() -> int:
    """Return the number of MPI processes (1 if mpi4py is not available)."""
    try:
        from mpi4py import MPI

        return MPI.COMM_WORLD.Get_size()
    except ImportError:
        return 1


def _git_info(path: str | None = None) -> tuple[str, str]:
    """Return the git branch and ``git describe`` of ``path``.

    ``path`` defaults to the pykmc package. Outside git, return
    ("unknown", "unknown").
    """
    path = path or os.path.dirname(os.path.abspath(__file__))

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", path, *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()

    try:
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        describe = git("describe", "--tags", "--match", "v[0-9]*", "--always")
        return branch, describe
    except (OSError, subprocess.SubprocessError):
        return "unknown", "unknown"


class LogKMC(LogManager):
    """Manage logging for the KMC, offering dynamic verbosity control.

    Extends `LogManager` to adjust logging levels for specified loggers
    (e.g., 'log', 'output') based on a simple verbosity setting (0-2).
    Provides convenience methods for KMC-specific log messages.

    Parameters
    ----------
    config_dict : dict[str, Any]
        Configuration dictionary for loggers in the format expected by logging.config.dictConfig.
    verbosity : int, optional
        Defines the loggers level (0=WARNING, 1=INFO, 2=DEBUG). Defaults to 1.
    n_cpus : int, optional
        Number of CPUs used, to compute the total CPU time. Defaults to the
        size of MPI.COMM_WORLD (1 if mpi4py is not available).

    """

    def __init__(
        self,
        config_dict: dict[str, Any],
        verbosity: int = 1,
        n_cpus: int | None = None,
    ) -> None:
        super().__init__(config_dict)
        self._verbosity = verbosity
        self._start_wall_time = time.perf_counter()
        self._n_cpus = n_cpus if n_cpus is not None else _get_n_cpus()
        # apply verbosity option modifying logger and handlers level
        self._apply_verbosity_level()

    # TODO : set level should be more robust, especially for the progress bar
    def _apply_verbosity_level(self) -> None:
        """Modify loggers and their handlers levels.

        Raises
        ------
        ValueError
           if verbosity value is not 0, 1 or 2.

        """
        if self._verbosity == 0:
            level = logging.WARNING
        elif self._verbosity == 1:
            level = logging.INFO
        elif self._verbosity == 2:
            level = logging.DEBUG
        else:
            raise ValueError("verbosity should be 0, 1 or 2")

        for logger_name in self._logger:
            logger = self._get_active_logger(logger_name)
            logger.setLevel(level)
            if (
                logger_name == "progress" and self._verbosity >= 2
            ):  # To pass debug level for progress bar
                logger.setLevel(logging.DEBUG)
            for handler in logger.handlers:
                if (
                    logger_name == "progress"
                    and isinstance(handler, ProgressHandler)
                    and self._verbosity >= 2
                ):
                    handler.setLevel(
                        logging.DEBUG
                    )  # always display bar in stdout bug only debug level for log_file
                else:
                    handler.setLevel(level)

    def title(self, logger_name: str) -> None:
        """Display pyKMC title to the logger.

        Parameters
        ----------
        logger_name : str
            the logger name.

        """
        self.info(logger_name, r"          |              ")
        self.info(logger_name, r",---.,   .|__/ ,-.-.,---.")
        self.info(logger_name, r"|   ||   ||  \ | | ||    ")
        self.info(logger_name, r"|---'`---|`   `` ' '`---'")
        self.info(logger_name, r"|    `---              ")
        self.info(logger_name, "\n")

    def write_build_info(self, logger_name: str) -> None:
        """Write the pyKMC version, the git branch/commit and the number of MPI ranks."""
        from . import __version__

        branch, commit = _git_info()
        self.info(logger_name, "pyKMC version : {}".format(__version__))
        self.info(logger_name, "Git branch    : {}".format(branch))
        self.info(logger_name, "Git commit    : {}".format(commit))
        self.info(logger_name, "MPI ranks     : {}".format(self._n_cpus))

    def write_parameters(
        self, logger_name: str, config: Config, width: int = 60, indent: int = 4
    ) -> None:
        """Write simulation parameter to the logger.

        Parameters
        ----------
        logger_name : str
            The logger name.
        config : Config
            The configuration Object
        width : int, optional
            Width of the lines, by default 60.
        indent : int, optional
            How many space define the indentation, by default 4.

        """
        centered_title = "SIMULATION PARAMETERS".center(width)
        separator = "=" * width
        self.info(
            logger_name, "\n{}\n{}\n{}".format(separator, centered_title, separator)
        )

        max_key_len = 0
        for _, model in config:
            if model is not None:
                for key, _ in model:
                    max_key_len = max(max_key_len, len(str(key)))

        for section, model in config:
            self.info(logger_name, section)
            if model is not None:
                for key, value in model:
                    self.info(
                        logger_name,
                        "{}{:<{}} : {}".format(" " * indent, key, max_key_len, value),
                    )
        self.new_line(logger_name)

    # Columns of the output file : (header, header width, value format)
    OUTPUT_COLUMNS = (
        ("Step", 8, "{:<8d}"),
        ("dT(s)", 13, "{:<13.6e}"),
        ("T(s)", 13, "{:<13.6e}"),
        ("E(eV)", 17, "{:<17.7f}"),
        ("Ea(eV)", 11, "{:<11.7f}"),
        ("Ref", 5, "{:<5d}"),
        ("k_evt(ps-1)", 13, "{:<13.6e}"),
        ("k_tot(ps-1)", 13, "{:<13.6e}"),
        ("drmax(A)", 9, "{:<9.2f}"),
        ("drtot(A)", 9, "{:<9.2f}"),
        ("Nmoved", 7, "{:<7d}"),
        ("dWall(s)", 10, "{:<10.2f}"),
        ("Wall(s)", 12, "{:<12.2f}"),
        ("CPU(s)", 12, "{:<12.2f}"),
    )

    def output_file_header(self, logger_name: str, disp_thr: float = 0.05) -> None:
        """Write the header of the output file.

        Parameters
        ----------
        logger_name : str
            The logger name.
        disp_thr : float, optional
            Displacement threshold (A) used to count moved atoms, by default 0.05.

        """
        # Information header :
        self.info(logger_name, "# Simulation Progress Tracking File")
        self.new_line(logger_name)
        self.info(logger_name, "# Column Details:")
        self.info(logger_name, "#   Step        : Simulation step number.")
        self.info(logger_name, "#   dT(s)       : Time elapsed for this specific step.")
        self.info(logger_name, "#   T(s)        : Total time since simulation start.")
        self.info(logger_name, "#   E(eV)       : Energy of the system.")
        self.info(
            logger_name,
            "#   Ea(eV)      : Activation energy barrier of the selected event.",
        )
        self.info(
            logger_name,
            "#   Ref         : Index in the reference table of the selected event.",
        )
        self.info(logger_name, "#   k_evt(ps-1) : Rate constant of the selected event.")
        self.info(
            logger_name,
            "#   k_tot(ps-1) : Total rate constant of all possible events at this step.",
        )
        self.info(
            logger_name,
            "#   drmax(A)    : Maximum atomic displacement since the previous step.",
        )
        self.info(
            logger_name,
            "#   drtot(A)    : Sum of displacements of atoms displaced by more than {} A since the previous step.".format(
                disp_thr
            ),
        )
        self.info(
            logger_name,
            "#   Nmoved      : Number of atoms displaced by more than {} A since the previous step.".format(
                disp_thr
            ),
        )
        self.info(logger_name, "#   dWall(s)    : Wall time of this step.")
        self.info(
            logger_name, "#   Wall(s)     : Total wall time since simulation start."
        )
        self.info(
            logger_name,
            "#   CPU(s)      : Total CPU time (Wall(s) x {} CPUs).".format(
                self._n_cpus
            ),
        )
        self.new_line(logger_name)
        # First line of the table
        header = " ".join(
            "{:<{}s}".format(name, width) for name, width, _ in self.OUTPUT_COLUMNS
        )
        self.info(logger_name, header.rstrip())
        self.info(logger_name, "-" * len(header.rstrip()))

    def table_line_info_kmc(
        self,
        logger_name: str,
        step: int,
        delta_t: float | None = None,
        total_time: float | None = None,
        total_energy: float | None = None,
        energy_barrier: float | None = None,
        num_reference_event: int | None = None,
        k_event: float | None = None,
        k_tot: float | None = None,
        disp_max: float | None = None,
        disp_tot: float | None = None,
        n_moved: int | None = None,
        step_wall_time: float | None = None,
    ) -> None:
        """Write a formatted line of simulation output values into the output table.

        The total wall time is measured since the creation of the logger, and
        the total CPU time is the total wall time multiplied by the number of CPUs.

        Parameters
        ----------
        logger_name : str
            The logger name.
        step : int
            Step number.
        delta_t : float, optional
            Time elapsed for this step (s).
        total_time : float, optional
            Total cumulative time (s).
        total_energy : float, optional
            Total energy (eV).
        energy_barrier : float, optional
            Selected event energy barrier (eV).
        num_reference_event : int, optional
            Index in the reference table of the selected event.
        k_event : float, optional
            Rate constant of the selected event (ps-1).
        k_tot : float, optional
            Total rate constant of all events (ps-1).
        disp_max : float, optional
            Maximum atomic displacement since the previous step (A).
        disp_tot : float, optional
            Sum of displacements of atoms displaced by more than the threshold (A).
        n_moved : int, optional
            Number of atoms displaced by more than the threshold.
        step_wall_time : float, optional
            Wall time of this step (s).

        """
        total_wall_time = time.perf_counter() - self._start_wall_time
        values = (
            step,
            delta_t,
            total_time,
            total_energy,
            energy_barrier,
            None if num_reference_event is None else int(num_reference_event),
            k_event,
            k_tot,
            disp_max,
            disp_tot,
            n_moved,
            step_wall_time,
            total_wall_time,
            total_wall_time * self._n_cpus,
        )
        formatted_values = [
            fmt.format(v) if v is not None else " " * width
            for (_, width, fmt), v in zip(self.OUTPUT_COLUMNS, values, strict=True)
        ]
        self.info(logger_name, " ".join(formatted_values).rstrip())

    def events_file_header(self, logger_name: str) -> None:
        """Write the header of the events file.

        Parameters
        ----------
        logger_name : str
            The logger name.
        """
        self.info(logger_name, "#Actif Events Informations File")
        self.info(logger_name, "\t #Type: The central atom's type.")
        self.info(
            logger_name, "\t #Central Atom: Index of the central atom of the event."
        )
        self.info(
            logger_name,
            "\t #Ref Event: Index of reference event in the reference table.",
        )
        self.info(
            logger_name, "\t #dE forward: Energy barrier of the forward reaction (eV)."
        )
        self.info(
            logger_name,
            "\t #dE backward: Energy barrier of the backward reaction (eV).",
        )
        self.info(logger_name, "\t #dE asym: |dE forward - dE backward| (eV).")
        self.info(logger_name, "\t #k: rate of the forward reaction (ps-1)")
        self.info(
            logger_name,
            "\t #dra_i: displacement between the initial positions and the saddle positions.",
        )
        self.info(
            logger_name,
            "\t #dra_f: displacement between the final positions and the saddle positions.",
        )
        self.info(logger_name, "\t #Refined: - T : The event has been refined.")
        self.info(logger_name, "\t #         - F : The event has not been refined.")
        self.new_line(logger_name)

    def events_file_step_first_line(self, logger_name: str, step: int) -> None:
        """Write the first line with the step information.

        Parameters
        ----------
        logger_name : str
            The logger name.
        step : int
            The KMC step.
        """
        self.info(logger_name, "#Step: {}".format(step))

    def events_applicable_info_line(
        self, logger_name: str, selected_event: int
    ) -> None:
        """Write the header line of the applicable events."""
        self.info(
            logger_name,
            "========== Applicable Events (Selected={}) ==========".format(
                selected_event
            ),
        )

    def events_basin_info_line(self, logger_name: str, selected_event: int) -> None:
        """Write the header line of the basin exit events."""
        self.info(
            logger_name,
            "========== Basin Exit Events (Selected={}) ==========".format(
                selected_event
            ),
        )

    def new_line(self, logger_name: str) -> None:
        """Write a new line in the logger.

        Parameters
        ----------
        logger_name : str
            The logger name.

        """
        self.info(logger_name, "")

    def progress_bar(
        self,
        logger_name: str,
        current_step: int,
        total_steps: int,
        bar_length: int = 40,
    ) -> None:
        """Display a progression bar.

        Parameters
        ----------
        logger_name : str
            The logger name.
        current_step : int
            Current step of the process.
        total_steps : int
            Total steps of the process.
        bar_length : int, optional
            Lenght of the progress bar, by default 40.

        """
        # Compute percentage
        percent = (current_step / total_steps) * 100

        # Dynamical bar colors
        bar_fill_color = Colors.WHITE.value

        if percent < 30:
            bar_fill_color = Colors.RED.value
        elif percent < 70:
            bar_fill_color = Colors.YELLOW.value
        else:
            bar_fill_color = Colors.GREEN.value

        # bar fill lenght
        filled_length = int(bar_length * current_step / total_steps)
        # all bar
        bar_segment = "#" * filled_length + "-" * (bar_length - filled_length)
        progress_message = (
            f"\r\t Progression: "
            f"{bar_fill_color}[{bar_segment}]{Colors.RESET.value}"
            f" {percent:.1f}% "
        )

        # Envoi du message via le logger
        self.debug(logger_name, progress_message)
        if bar_length == filled_length:
            self.debug(logger_name, "\n")

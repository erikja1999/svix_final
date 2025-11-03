import sys


def print_progress_bar(iteration, total, prefix="", suffix="", length=50, fill="█"):
    """Prints a console progress bar to indicate the completion percentage.

    Args:
        iteration (int): Current iteration number (starting at 1).
        total (int): Total number of iterations.
        prefix (str, optional): String to display before the progress bar. Defaults to "".
        suffix (str, optional): String to display after the progress bar. Defaults to "".
        length (int, optional): Total character length of the progress bar. Defaults to 50.
        fill (str, optional): Character used to fill the completed portion of the bar. Defaults to "█".

    Returns:
        None: Writes the progress bar to stdout and flushes; prints a newline when complete.
    """
    percent = ("{0:.1f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + "-" * (length - filled_length)
    sys.stdout.write(f"\r{prefix} |{bar}| {percent}% {suffix}")
    sys.stdout.flush()
    # Print New Line on Complete
    if iteration == total:
        print()

import pandas as pd


class OptionCleaningDiagnostics:
    def __init__(self, time_frame=""):
        self.steps = []
        self.counts = []
        self.time_frame = time_frame

    def log(self, step_name, df):
        if isinstance(df, pd.DataFrame):
            self.steps.append(step_name)
            self.counts.append(len(df))
        else:
            self.steps.append(step_name)
            self.counts.append("N/A")

    def to_dataframe(self):
        return pd.DataFrame({"Step": self.steps, "Number of Options": self.counts})

    def to_latex(self, caption=None):
        if caption is None:
            caption = (
                f"Option Cleaning Steps ({self.time_frame})"
                if self.time_frame
                else "Option Cleaning Steps"
            )

        label = (
            f"tab:option_cleaning_{self.time_frame.replace('-', '_')}"
            if self.time_frame
            else "tab:option_cleaning"
        )

        return self.to_dataframe().to_latex(
            index=False, caption=caption, label=label, escape=False
        )

    def save_latex(self, filename):
        """Save LaTeX table to file"""
        with open(filename, "w") as f:
            f.write(self.to_latex())

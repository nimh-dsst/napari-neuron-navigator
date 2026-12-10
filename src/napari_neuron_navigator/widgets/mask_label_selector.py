"""Searchable checkbox dropdown for the values present in mask volumes."""

from __future__ import annotations

from .neuron_query import MultiSelect


class MaskLabelSelector(MultiSelect):
    def __init__(self, parent=None):
        self._empty_text = "No nonzero labels"
        super().__init__("Label values", parent)
        self.search.setPlaceholderText("Find label values…")
        self.menu().addSeparator()
        self.select_all_action = self.menu().addAction("Select all labels")
        self.select_all_action.triggered.connect(
            lambda: self.set_selection([v for v, _ in self._options], emit=True)
        )
        self.clear_action = self.menu().addAction("Clear selection")
        self.clear_action.triggered.connect(lambda: self.set_selection((), emit=True))

    def set_values(self, values, *, reset=False, empty_text="No nonzero labels"):
        """Keep a subset on refresh; include new values when all were selected."""
        values = tuple(str(value) for value in sorted(values))
        previous = set(self.selection())
        select_all = reset or len(previous) == len(self._options)
        self._empty_text = empty_text
        self.set_options([(v, v) for v in values], retain_missing=False)
        self.set_selection(
            values if select_all else [v for v in values if v in previous]
        )
        self.setEnabled(bool(values))
        if reset:
            self.search.clear()

    def selected_labels(self):
        if not self._options:
            return None
        selected = tuple(sorted(map(int, self.selection())))
        if not selected:
            raise ValueError("Select at least one label value.")
        # Preserve the usual all-positive behavior, including integer IDs in
        # editable copies, when the user has not restricted the foreground.
        return None if len(selected) == len(self._options) else selected

    def _display(self):
        super()._display()
        if not self._options:
            self.setText(self._empty_text)
        elif len(self.selection()) == len(self._options):
            self.setText(f"All labels ({len(self._options)})")
        elif not self.selection():
            self.setText("No labels selected")

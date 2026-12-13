# Application structure

## Dependency boundaries

- **`src/core`** contains application contracts and services: algorithm and generator registries, saved configurations and migration, bounded logging history, image dataset decoding, and process-based clustering execution. It does not import UI pages or widgets.
- **`src/algorithms` / `src/generation`** implement the registered strategies. Importing these packages registers available implementations, including inside spawned workers; this remains explicit rather than introducing plugin discovery during a structural refactor.
- **`src/ui`** contains feature-level presentation and workflows. Algorithm and dataset controllers handle configuration actions and persistence errors. The logs controller handles console formatting and export. The Results area contains the result page and its Qt thread adapter.
- **`src/widgets`** contains reusable visual controls: configuration collections/cards, result cards, parameter editors, and interactive previews.
- **`src/util`** is reserved for stateless analysis and validation helpers, not application registries, repositories, or execution lifecycles.

Core is not a Qt-free package: image decoding uses `QImage`/`QImageReader`, and logging uses a Qt signal bridge. These do not construct GUI widgets. `ResultsWorker`, which owns the Qt thread/signal lifecycle, belongs to `src/ui/results`, not the execution backend. Numeric execution records remain shared between the backend and result views; there is no duplicate UI `ResultRecord`.

## Main window responsibilities

The old MainWindow folder was too crowded: it held image codecs, a generic card collection, result presentation, and all configuration actions. Its Python class also handled log formatting and dataset preview generation.

MainWindow now loads the application shell, composes feature controllers and views, and coordinates the remaining cross-feature run/busy/close state. Dataset actions and caching live in `DatasetController`; algorithm actions in `AlgorithmController`; log rendering and toolbar actions in `LogConsoleController`. The remaining Results lifecycle is small and directly controls both configuration tabs and the status bar, so a separate run controller is not currently necessary.

## Designer forms and naming

Qt object names use **snake_case**, with semantic names such as `algorithm_table`, `config_name_label`, `confirm_button`, and `results_scroll`. Layouts, spacers, and form roots follow the same convention. Python class names and Qt property names retain their normal Qt conventions.

Static layouts and controls belong in `.ui` files. The application shell has empty, named feature layouts instead of a throwaway demonstration card. Configuration collections and Results scroll contents have Designer shells. Typed parameter editors load their forms at runtime and no longer depend on ignored generated `ui_*.py` files. `load_widget_form` provides the shared loading and wrapper-layout behavior for reusable widgets.

Keep Python construction for things whose number, type, or ownership is determined at runtime:

- registered strategy parameter controls;
- configuration/result cards, result groups, and reflow;
- lazy Matplotlib previews and image scenes;
- the algorithm-selection splitter and editable strategy panel;
- the run status indicator and its lifecycle.

A new visual widget is justified by a reusable view or a distinct layout, not simply by a long controller method. Existing cards and parameter controls are reused rather than adding separate image/dataset card subclasses.

## File-size decisions

- MainWindow needed responsibility extraction, not arbitrary line-count splitting.
- The algorithm table model, filter, and checkbox delegate share a presentation responsibility and live together in `strategy_table.py` rather than in the selection dialog.
- The process execution service retains scheduling, cancellation, and bounded process cleanup together; the Qt worker is separate. Splitting its cleanup helpers into generic process utilities would hide their ownership assumptions.
- Individual algorithm modules remain one implementation per file. Their length alone does not justify fragmenting each strategy.
- `NumParameter` remains one focused control: slider mapping, editable ranges, integer validation, and infinity behavior are tightly coupled. A separate numeric-state abstraction is only worthwhile if another control needs that behavior.

## Verification

Run the offscreen suite from the project root:

```powershell
$env:PYTHONUTF8='1'; $env:QT_QPA_PLATFORM='offscreen'; python -m unittest discover -s test
```

Architecture tests check form object names, manifest paths, core/UI boundaries, and runtime form loading. Feature tests cover configuration rollback, lazy previews, logs, cancellation, and actual spawned execution.

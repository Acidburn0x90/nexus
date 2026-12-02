# Tool guidance
- `read_file`: read <=120 lines near the target; avoid generated files.
- `list_dir`: inspect one directory; avoid deep recursive dumps.
- `glob_files`: find filename patterns under a narrow root; cap results.
- `grep_search`: locate symbols with targeted patterns and bounded matches.
- `edit_file`: replace unique context; reread the changed region.
- `write_file`: create or replace a whole file only when intended.
- `run_command`: run bounded checks; inspect exit status and errors.
- `load_skill`: load the full skill before applying its workflow.
- `send_file`: deliver artifacts through the guarded drop directory.
After edits, run focused syntax/tests and diagnose every nonzero exit.

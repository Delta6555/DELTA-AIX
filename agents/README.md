# Agent specs

Each trained agent is saved here as `<name>.json`: its job description, version,
exam score and approval status. Specs are produced by `python -m delta train <name>`
and only go live after `python -m delta approve <name> --by "<reviewer>"`.
Review changes to these files the same way you review code.

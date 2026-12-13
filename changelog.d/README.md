# Changelog fragments

Each pull request adds a small file here describing its change, instead of
editing `CHANGES` directly. This avoids merge conflicts between pull requests.
At release time, `towncrier build` collects the fragments into `CHANGES` and
deletes them.

Name the file `<issue or PR number>.<type>.md`, e.g. `2565.other.md`, containing
one line in the same style as existing `CHANGES` entries (no leading `- `, no
trailing issue number; towncrier adds those):

```
Speed up `to_units_container` by using `isinstance` instead of `mro()`
```

For a change with no issue or PR number, start the name with `+`,
e.g. `+fix-correlate.bugfix.md`. To link an entry to several issues, add one
file per issue with the same text. For several entries with the same number,
add a counter: `2571.version.md`, `2571.version.1.md`.

Types:

| type | section |
| ------------ | ------------------ |
| `version` | Version changes |
| `major` | Major changes |
| `units` | Units and parsing |
| `formatting` | Formatting changes |
| `numpy` | NumPy |
| `bugfix` | Bugfixes |
| `other` | Other changes |

Preview the next release's notes with:

```
pixi exec towncrier build --draft --version X.Y.Z
```

Pull requests that need no changelog entry (CI, docs typos, ...) can be given
the `skip-changelog` label.

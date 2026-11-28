# Release process

Publish and verify a release candidate (RC) on [TestPyPI](https://test.pypi.org/project/pretab/)
before publishing a stable release to [PyPI](https://pypi.org/project/pretab/).
The bump commands create the tags locally. Pushing a release tag starts publishing.

## Before you start

- Start with a clean working tree.
- Make sure you can push release tags and that the `testpypi-publish` and `pypi-publish`
  GitHub Environments allow those tags. They use
  [trusted publishing](https://docs.pypi.org/trusted-publishers/), so you do not need an API token.
- Check the expected version against the [versioning rules](contributing.md#versioning).
  Let Commitizen update the version and changelog when you run the bump.
- Run `git --version` if you are unsure which Git version you have. The branch
  commands below use `git switch`, introduced in
  [Git 2.23](https://github.com/git/git/blob/v2.23.0/Documentation/RelNotes/2.23.0.txt).
  On older versions, use `git checkout main` to switch to `main` and
  `git checkout -b release/vX.Y.Z` to create the release branch.

```{warning}
If a preview proposes a different version than you expect, stop before running
the bump. Push only the intended tag, not all local tags.
```

## 1. Publish a release candidate

| Step                         | What to do                                                                                                                                     |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Update `main`             | Run `git switch main` and `git pull --ff-only`.                                                                                                |
| 2. Create the release branch | Run `git switch -c release/vX.Y.Z`. Use the intended stable version without an RC suffix.                                                      |
| 3. Run the checks            | Run `just check`, `just test`, and `just docs` on the release branch.                                                                          |
| 4. Preview and tag           | Run `just bump-rc-preview`. If the version and changelog look right, run `just bump-rc` to commit the bump and create `vX.Y.ZrcN`.             |
| 5. Publish                   | Run `git push origin release/vX.Y.Z`, then `git push origin vX.Y.ZrcN`. GitHub Actions publishes to TestPyPI and creates a GitHub pre-release. |
| 6. Confirm the candidate     | Wait for the TestPyPI install check in GitHub Actions to pass. Confirm the exact candidate version is listed on TestPyPI.                      |

If the candidate fails, fix the problem on the release branch and run the checks
again. Preview and bump as before, then push the branch and the new tag, such as
`vX.Y.Zrc2`. Do not reuse the previous tag.

## 2. Publish the stable release

Continue only after the release candidate passes.

| Step                   | What to do                                                                                                                                                  |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Merge into `main`   | Open a pull request from the release branch into `main`. Merge after approval and passing CI checks.                                                        |
| 2. Update `main`       | Run `git switch main` and `git pull --ff-only`.                                                                                                             |
| 3. Preview and tag     | Run `just bump-preview`. Confirm the version matches the candidate without the `rcN` suffix. Run `just bump` to commit the stable bump and create `vX.Y.Z`. |
| 4. Publish             | Run `git push origin main`, then `git push origin vX.Y.Z`. GitHub Actions publishes to PyPI and creates the GitHub Release.                                 |
| 5. Confirm the release | Wait for the workflow to succeed. Confirm the exact version appears on PyPI and has a matching GitHub Release.                                              |

## What runs when

Pushing a branch does not publish a package. CI and docs run on pushes to `main`
and `release/**`. CI runs on pull requests into `main`, while docs run when
relevant files change. Release tags also trigger a standalone docs build.

### QA gate checks

Both publish workflows wait for CI and docs to pass on the tagged commit before
uploading. CI checks lint, types, the package build, coverage, and tests across
supported Python versions, platforms, and dependency configurations. The publish
workflows also check that the tag matches the package version and run Quickstart
against the built wheel in a clean environment before upload. After upload, the
RC workflow also installs the candidate from TestPyPI and checks that it imports.

```{tip}
To build a wheel and source distribution without publishing, run `build-check.yml`
from the GitHub Actions tab.
```

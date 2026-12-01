# Integrating without overwriting the existing marrowp history

The companion Git bundle is a local release repository. It contains the full code and frozen evidence; review repository visibility, data permissions, and absolute paths embedded in historical logs/manifests before publishing. No direct GitHub push has been made. For local integration:

```bash
cd /path/to/marrowp
# Make sure the working tree is clean first.
git switch -c research/final-recoverability
# The bundle path must be absolute.
git fetch /absolute/path/to/marrow_research.bundle main:refs/heads/final-research-import
git subtree add --prefix=research/final-recoverability final-research-import
```

This preserves the original Phase 10 root and history and imports the full release under a distinct subdirectory. From that subdirectory use the root main.py of the release. Review before deciding what to publish. This is not a migration of Phase 10 code into one common model abstraction; it is safe release integration.

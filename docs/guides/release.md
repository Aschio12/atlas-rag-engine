# Releases

Versions follow [semantic versioning](https://semver.org). Until 1.0, a minor version may change
the API. The engine and Studio use the same version number.

1. Set the version: `app/__init__.py` in the engine, `package.json` (and the lock file) in Studio.
2. Add a `## X.Y.Z - YYYY-MM-DD` section to each `CHANGELOG.md`, and update the image tags in
   `docker-compose.prod.yml`.
3. Merge, wait for CI to pass, then tag:

    ```bash
    git tag vX.Y.Z && git push origin vX.Y.Z
    ```

The Release workflow checks the tag against the code, pushes
`ghcr.io/aschio12/atlas-rag-engine` (or `-studio`) as `X.Y.Z`, `X.Y` and `latest`, and creates the
GitHub Release from the changelog section. Images are built for `linux/amd64`.

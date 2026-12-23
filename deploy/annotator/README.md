# Annotator on WATcloud

Runs `wato_ingest annotate` (the 3D box labeller, `src/ingest/README.md`,
"Labelling a chunk together") on WATcloud's Kubernetes cluster, so
WATonomous members can label one chunk together through Teleport. The app
and this deployment are versioned together here: a change to either is one
commit, and an image is built from the same checkout.

```
browser --https://watonomous.teleport.sh ("GitHub (WATonomous)")--> Teleport app access
  --Teleport-Jwt-Assertion--> Service eve-annotator:8770 --> annotator (verifies the JWT)
```

| File | What it is |
|---|---|
| `annotator.yaml` | PVC, Deployment and Service in namespace `eve` |
| `upload-chunk.sh` | streams one chunk's annotator inputs and its label store into the volume |
| `backup-labels.sh` | copies the label stores back to `data/annotator_backups/` (gitignored) |

- **Who gets in.** GitHub teams in the WATonomous org:
  - `eve-labellers` open the app;
  - `eve-labelling-reviewers` too, and their token carries the
    `eve-reviewer` role, so they mark frames done and change any object;
  - `eve-k8s-admins` run kubectl in `eve`.

  A team change applies at the person's next sign-in (sessions last up to
  12 h). Usernames are GitHub logins, compared lowercased. There are no admins
  here: nobody reassigns objects.
- **What runs.** One PVC (10Gi, `csi-cephfs-sc`), a Deployment (1 replica,
  `Recreate`, 250m / 1Gi requested, 1 CPU / 2Gi limits; chunk 0005 peaks at
  0.52 GB; unprivileged as uid 1000) and a Service labelled `team: eve` with
  `appProtocol: http` and `teleport.dev/name: wato-annotate`. Teleport
  discovers the Service; nothing else reaches it, and the annotator answers
  401 to any request without a JWT signed by the cluster's key.
- **Image.** The ingest deploy image under its own tag, digest-pinned in
  `annotator.yaml`. It must be public: the cluster has no pull secret.
- **Data.** The volume holds only what the annotator reads (2.2 GB for chunk
  0005) and the label stores. While the cluster serves a chunk, its store is
  the one people edit: don't also open that chunk with
  `./watod run ingest annotate`. The volume isn't backed up, so
  `backup-labels.sh` is the backup.

Commands below run from the repository root, with `tsh` and `kubectl` on
the PATH.

## Log in

tsh's GitHub login calls back to the machine it runs on. On a remote
machine, forward a port (VS Code's Ports tab, or
`ssh -L 38080:127.0.0.1:38080 <machine>`) and open the link it prints:

```bash
tsh login --proxy=watonomous.teleport.sh --auth=watonomous_github_connector \
    --bind-addr=127.0.0.1:38080 --browser=none
tsh kube login wato-kube
kubectl -n eve get pods
```

Scripts and scheduled backups need this session; log in again when it
expires.

## Release an app change

The page (`src/ingest/src/wato_ingest/annotate/static/`) and the server are
in the image, so any change ships as a new image.

1. Test: `PYTHONPATH=src/common/src:src/ingest/src:src/ingest/tests python3 -m pytest -p no:anyio src/ingest/tests`.
2. Build under a new tag (not the branch tag, so the pipeline's images don't
   change):

   ```bash
   export TAG=annotate-$(date +%Y%m%d) WATO_GIT_COMMIT=$(git rev-parse HEAD) \
       WATO_GIT_DIRTY=$([ -n "$(git status --porcelain)" ] && echo true || echo false) \
       WATO_BUILD_TIME=$(date -u +%FT%TZ)
   C="docker compose --env-file modules/.env -f modules/docker-compose.yaml"
   $C --profile ingest_pre build && $C --profile ingest build ingest
   ```
3. Push with an account that may write the `wato_world/ingest` package (a
   PAT with `write:packages`). On a shared machine use your own Docker
   config, so the machine's login stays as it is:

   ```bash
   export DOCKER_CONFIG=~/.docker-$USER-ghcr
   echo "$GH_PAT" | docker login ghcr.io -u <github-login> --password-stdin
   docker push ghcr.io/watonomous/wato_world/ingest:$TAG
   ```

   A new package must be made public once (org Packages → `wato_world/ingest`
   → Package settings → Change visibility). Check from a logged-out client:
   `DOCKER_CONFIG=$(mktemp -d) docker manifest inspect ghcr.io/watonomous/wato_world/ingest:$TAG`.
4. Put `...:$TAG@sha256:<digest the push printed>` in both `image:` lines of
   `annotator.yaml` and apply:
   `kubectl -n eve apply -f deploy/annotator/annotator.yaml`. `Recreate`
   stops the old pod before the new one starts (10–30 s down); every edit is
   already saved, and people reload the page (it isn't cached).

## Label another chunk

Tell people first: open pages stop working. The server refuses their saves and
they say to reload; an edit made in the last second, or while the pod was down,
isn't saved.

1. `deploy/annotator/backup-labels.sh`
2. `kubectl -n eve exec deploy/eve-annotator -c annotator -- rm /data/artifacts/.ready`
3. Change `--bag` / `--chunk` in `annotator.yaml`, then
   `kubectl -n eve apply -f deploy/annotator/annotator.yaml`. The new pod
   waits in `Init:0/1`.
4. `deploy/annotator/upload-chunk.sh --bag <bag> --chunk <chunk>` (about a
   minute for 2 GB). It sends the chunk's existing label store if there is
   one, so drafts or earlier labels carry over.

Earlier chunks' files and labels stay on the volume, so going back needs no
upload. Each chunk takes about 2 GB; raise `storage:` and apply to grow the
volume.

## Get the labels out

```bash
deploy/annotator/backup-labels.sh
```

This writes `data/annotator_backups/<UTC time>/annotator/<chunk>/` and points
`data/annotator_backups/latest` at it. Schedule it while people label (the
crontab line is in the script). To export to `gt_boxes`, copy the backup's
`labels.json` over `data/artifacts/raw/<bag>/labelling/annotator/<chunk>/labels.json`
and run `./watod run ingest export-labels --bag <bag>`.

## First deployment / if it breaks

- `kubectl -n eve apply -f deploy/annotator/annotator.yaml`, then
  `deploy/annotator/upload-chunk.sh` once the pod waits in `Init:0/1`.
- `kubectl -n eve logs deploy/eve-annotator` should say `users from
  Teleport (... aud http://eve-annotator.eve.svc.cluster.local:8770)`, and
  `wato-annotate` appears under Resources at https://watonomous.teleport.sh/
  within a few minutes (else ask WATcloud).
- A 401 for everyone with `Teleport JWT refused: Invalid audience (token
  iss '...', aud [...])` in the log: put the token's aud in
  `--teleport-audience` (or iss in `--teleport-issuer`) and apply.
- Quota (namespace `eve`): 2 CPU / 4Gi requested and 4 CPU / 8Gi limits in
  total, 100Gi and at most 10 PVCs. WATcloud raises them on request.

# A public demo

The aim: strangers can ask questions about sample data, cannot add anything, and cannot run up a
bill. You need a server ([Deploy on a server](deploy.md)) and a model API key; both cost money.

Use only public or made-up data. The sample corpus is made up.

1. In `prod.env` keep `REGISTRATION_OPEN=false` and `WORKSPACE_CREATION_OPEN=false`, set the
   quotas, and fill in the `DEMO_*` values. `DEMO_PASSWORD` is the owner's and stays private.
2. Start the stack, then load the sample:

    ```bash
    docker compose -f docker-compose.prod.yml --env-file prod.env up -d
    docker compose -f docker-compose.prod.yml --env-file prod.env \
      run --rm -e MIGRATE_ON_START=false api atlas demo seed
    ```

3. Open Studio. The sign-in page offers the visitor account, which has the read-only `viewer` role.
4. Set a spending limit with your model provider too. It is the only hard ceiling.

## Studio on Vercel instead

Import `atlas-rag-studio` into Vercel and set `ATLAS_API_URL` to your engine's address (and
`ATLAS_DEMO_EMAIL` / `ATLAS_DEMO_PASSWORD` to offer the visitor account). Set `CORS_ORIGINS` in
`prod.env` to the Vercel address.

## What visitors share

- Everyone uses the same visitor account, so they see and can delete each other's chats. Say so on
  the page that links to the demo, and clear it now and then.
- `RATE_LIMIT_PER_MINUTE` and `QUOTA_QUESTIONS_PER_DAY` are per workspace, so one heavy visitor can
  use up everyone's allowance for the day.
- A question asked with the agent strategy makes several model calls and counts as one question.

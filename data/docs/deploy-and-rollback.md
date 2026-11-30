# Deployment and Rollback

Helios services deploy through a staged pipeline: canary, then 25 percent of the fleet, then the full fleet.

## Canary stage

Each release first goes to the canary pool for 30 minutes. The canary is promoted automatically only if the error rate stays below 0.5 percent and p99 latency stays within 10 percent of the previous release.

## Rollback

Roll back with `helios-deploy rollback <service> --to <previous-version>`. A rollback restores the previous container image and configuration together. Rollbacks do not need approval during an active incident; outside an incident they need approval from the service owner.

Database schema migrations are never rolled back automatically. A migration must be backward compatible with the previous release for at least one full release cycle, so that application rollbacks stay safe.

## Freeze windows

Deploys to production are frozen from 18:00 Friday to 08:00 Monday local time, and during announced holiday freezes. Emergency fixes during a freeze require incident commander approval.

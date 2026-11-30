# Incident Response Process

This document defines how the Helios platform team declares, runs and closes incidents.

## Severity levels

- **SEV1**: a full outage of training or inference for more than one customer, or any data loss. Page the incident commander immediately. Target time to acknowledge is 5 minutes.
- **SEV2**: a partial outage or major degradation affecting one customer or one region. Target time to acknowledge is 15 minutes.
- **SEV3**: a minor issue with a workaround. Handle during business hours; no page.

## Roles

Every SEV1 and SEV2 incident has an incident commander, a communications lead and at least one responder. The incident commander owns decisions and does not debug. The communications lead posts status updates every 30 minutes for SEV1 and every 60 minutes for SEV2.

## Closing an incident

An incident is resolved when customer impact has ended and the fix has been verified with telemetry for at least 30 minutes. A blameless postmortem is required for every SEV1 and SEV2, due within 5 business days of resolution. Postmortems must list action items with an owner and a due date.

## Contacts

The current on-call rotation is in the paging tool. For escalation to the platform director, email platform-director@helios.example.com or call 469-555-0142.

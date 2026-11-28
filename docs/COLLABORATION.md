# Collaboration

Foundation work lands through `chore/project-foundation`. Future backend work uses `feat/backend-pipeline`; the frontend teammate uses `feat/frontend` and owns `apps/web/`.

Coordinate API changes before modifying `contracts/openapi.yaml`: update the contract, synthetic fixtures, and affected consumers together. Keep commits focused and run integration checks before combining branches. Do not overwrite work outside your ownership boundary.

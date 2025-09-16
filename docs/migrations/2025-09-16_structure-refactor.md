# Structure Refactor (2025-09-16)

## Summary
- Introduced initial src/ scaffolding with config/.
- Prepared target layout for gradual migration.
- Kept code functional; no destructive changes.

## Moves (this step)
- Added src/config/config.py (copy of root config.py) for future import stabilization.
- Created directories: src/, pps/, scripts/, models/weights/, docs/migrations/, obsolete/2025-09-16/.

## Next steps (planned)
- Move data_loader.py, preprocessing.py, models.py, 	raining.py, evaluation.py, isualization.py into src/ and update imports (rom src.<module> import ).
- Move entry scripts to pps/ or scripts/ and wire CLI entrypoints.
- Move .pth to models/weights/ and symlink or update consumers.
- Add Git LFS tracking for large model files.

## Import guidance
- Prefer absolute imports from src root once migration completes, e.g. rom src.training.training import train_model.

## Rollback
- Checkout main branch to restore pre-refactor tree.


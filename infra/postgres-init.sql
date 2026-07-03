-- Production database extensions. Schema itself is created by SQLAlchemy
-- (kaldun init-db); this file enables the extensions the spec calls for.
CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS vector;

-- After first `kaldun init-db` against Postgres, promote the big time-keyed
-- tables to hypertables (idempotent, safe to re-run):
--   SELECT create_hypertable('panel_observations', 'obs_date', migrate_data => true);
--   SELECT create_hypertable('world_states', 'date', migrate_data => true);
-- and, optionally, migrate embedding blobs to pgvector columns:
--   ALTER TABLE news_items ADD COLUMN IF NOT EXISTS embedding_vec vector(384);

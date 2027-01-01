export type RunMetadata = { run_id?: string; seed?: number; started_at?: string; completed_at?: string | null };
export default function RunDetails({ run_id, seed, started_at, completed_at }: RunMetadata) {
  if (!run_id) return <p className="run-details"></p>;
  return <div className="run-details" aria-live="polite"><span>Run <code title={run_id}>{run_id.slice(0, 8)}</code></span><span>Seed <code>{seed}</code></span>{started_at && <span>Started {new Date(started_at).toLocaleString()}</span>}{completed_at && <span>Finished {new Date(completed_at).toLocaleString()}</span>}</div>;
}

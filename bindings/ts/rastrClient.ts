// Zero-dependency TypeScript wrapper for the `rastr` command-line interface.
// No @types/node is required: Node built-ins are loaded through require().

declare function require(name: string): any;
declare const process: any;
const { spawnSync } = require('node:child_process');

/** Supported `rastr schema --kind` values. */
export type SchemaKind = 'scene' | 'plan' | 'scopes' | 'all';

/** Optional configuration for {@link RastrClient}. */
export interface RastrClientOptions {
  /** Path or name of the `rastr` executable (default: `rastr`). */
  rastrBin?: string;
  /** Per-command timeout in milliseconds (default: 120000; 0 disables). */
  timeoutMs?: number;
  /** Maximum stdout/stderr buffer in bytes (default: 16 MiB). */
  maxBuffer?: number;
  /** Working directory for the spawned process. */
  cwd?: string;
  /** Environment overrides for the spawned process. */
  env?: Record<string, string>;
}

/** Thin subprocess client for `rastr schema`, `scopes`, and `plan` output. */
export class RastrClient {
  private readonly rastrBin: string;
  private readonly timeoutMs: number;
  private readonly maxBuffer: number;
  private readonly cwd?: string;
  private readonly env?: Record<string, string>;

  constructor(options: RastrClientOptions = {}) {
    this.rastrBin = options.rastrBin ?? 'rastr';
    this.timeoutMs = options.timeoutMs ?? 120000;
    this.maxBuffer = options.maxBuffer ?? 16 * 1024 * 1024;
    this.cwd = options.cwd;
    this.env = options.env;
  }

  private run(args: string[]): string {
    const result = spawnSync(this.rastrBin, args, {
      encoding: 'utf8',
      timeout: this.timeoutMs,
      maxBuffer: this.maxBuffer,
      cwd: this.cwd,
      env: this.env,
    });
    if (result.error) {
      throw new Error(
        `failed to execute \`${this.rastrBin}\`: ${result.error.message}`
      );
    }
    if (result.status !== 0) {
      const stderr = String(result.stderr ?? '').trim();
      const status =
        result.status === null
          ? `signal ${String(result.signal)}`
          : `exit code ${String(result.status)}`;
      throw new Error(
        `rastr ${args.join(' ')} failed (${status}): ${stderr}`
      );
    }
    return String(result.stdout ?? '');
  }

  /** Runs `rastr <args>` and parses stdout as a JSON object. */
  runJson(args: string[]): any {
    const stdout = this.run(args);
    try {
      return JSON.parse(stdout);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      throw new Error(`rastr produced invalid JSON: ${message}`);
    }
  }

  /** Returns the JSON Schema document for `kind` (`scene`, `plan`, `scopes`, or `all`). */
  schema(kind: SchemaKind = 'all'): any {
    return this.runJson(['schema', '--kind', kind]);
  }

  /** Returns the deterministic color scopes JSON report. */
  scopes(inputPath: string, frame?: number): any {
    const args: string[] = ['scopes', inputPath];
    if (frame !== undefined) {
      args.push('--frame', String(frame));
    }
    return this.runJson(args);
  }

  /** Returns the deterministic plain-text `--plan` summary for a scene YAML file. */
  plan(sceneYamlPath: string): string {
    return this.run(['compile', sceneYamlPath, '--plan']);
  }
}

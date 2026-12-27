import {
  computeBackoffMs,
  findMelExecutable,
  MelServerLauncher,
  NonRetryableServerError,
  parseReadyLine,
  type ServerLogger,
  type ServerManagerConfig,
  type ServerStateSnapshot,
  type SpawnFn,
} from "../../../shared/mel-launcher";
import { FetchLike, MelApiClient } from "./apiClient";
import { HealthInfo } from "./types";

export {
  computeBackoffMs,
  findMelExecutable,
  NonRetryableServerError,
  parseReadyLine,
};
export type {
  ServerLogger,
  ServerManagerConfig,
  ServerStateSnapshot,
  SpawnFn,
};

/**
 * VS Code extension wrapper around the shared `MelServerLauncher` (`shared/mel-launcher`).
 * Binds `MelApiClient` so existing extension code and tests work unchanged.
 */
export class MelServerManager extends MelServerLauncher<MelApiClient, HealthInfo> {
  constructor(options: {
    getConfig: () => Promise<ServerManagerConfig>;
    logger: ServerLogger;
    spawnFn?: SpawnFn;
    fetchImpl?: FetchLike;
    readyTimeoutMs?: number;
    healthPollMs?: number;
    healthFailureThreshold?: number;
    maxRestartAttempts?: number;
    isTurnActive?: () => boolean;
  }) {
    super({
      ...options,
      createClient: (baseUrl, token, fetchImpl) => new MelApiClient(baseUrl, token, fetchImpl),
      checkHealth: (client) => client.getHealth(),
      clientLabel: "VS Code extension",
      executableSettingHint: "mel.executablePath",
      restartHint: 'Run "Mel: Restart Server" to try again.',
    });
  }
}

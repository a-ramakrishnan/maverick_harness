import * as vscode from "vscode";

import { ChangesTreeItem, MelChangesTreeProvider } from "./changesView";
import {
  ApprovalCoordinator,
  MEL_DIFF_SCHEME,
  MelDiffContentProvider,
} from "./diffApproval";
import { MelPanelProvider } from "./panelProvider";
import { MelServerManager, ServerManagerConfig } from "./serverManager";
import { DiffScope } from "./types";
import { resolveWorkspaceRealPath } from "./workspace";

const ATTACH_TOKEN_SECRET_KEY = "mel.attachToken";

let activeServerManager: MelServerManager | null = null;
let activePanelProvider: MelPanelProvider | null = null;

export function activate(context: vscode.ExtensionContext): void {
  const output = vscode.window.createOutputChannel("Mel");
  context.subscriptions.push(output);

  const getConfig = async (): Promise<ServerManagerConfig> => {
    const cfg = vscode.workspace.getConfiguration("mel");
    const secretToken = (await context.secrets.get(ATTACH_TOKEN_SECRET_KEY)) ?? "";
    const configuredToken = cfg.get<string>("attachToken", "").trim();
    const folder = vscode.workspace.workspaceFolders?.[0];
    return {
      executablePath: cfg.get<string>("executablePath", ""),
      attachUrl: cfg.get<string>("attachUrl", ""),
      attachToken: secretToken.trim() || configuredToken,
      extraArgs: cfg.get<string[]>("extraArgs", []),
      allowApiAutoApprove: cfg.get<boolean>("allowApiAutoApprove", false),
      workspaceRoot: folder ? resolveWorkspaceRealPath(folder.uri.fsPath) : null,
    };
  };

  const serverManager = new MelServerManager({
    getConfig,
    logger: {
      info: (msg) => output.appendLine(`[${new Date().toISOString()}] ${msg}`),
      error: (msg) => output.appendLine(`[${new Date().toISOString()}] ERROR: ${msg}`),
    },
  });
  activeServerManager = serverManager;

  const diffProvider = new MelDiffContentProvider();
  context.subscriptions.push(
    diffProvider,
    vscode.workspace.registerTextDocumentContentProvider(MEL_DIFF_SCHEME, diffProvider),
  );

  const approvalCoordinator = new ApprovalCoordinator(diffProvider);
  const changesProvider = new MelChangesTreeProvider(diffProvider);
  context.subscriptions.push(
    vscode.window.registerTreeDataProvider("mel.changesView", changesProvider),
  );

  const panelProvider = new MelPanelProvider({
    extensionUri: context.extensionUri,
    serverManager,
    changesProvider,
    approvalCoordinator,
    showLogs: () => output.show(true),
  });
  activePanelProvider = panelProvider;
  serverManager.setTurnActiveChecker(() => panelProvider.hasAnyActiveTurn());

  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider(
      MelPanelProvider.viewType,
      panelProvider,
      { webviewOptions: { retainContextWhenHidden: true } },
    ),
  );

  // Commands
  context.subscriptions.push(
    vscode.commands.registerCommand("mel.newSession", () => {
      void panelProvider.createSession();
    }),
    vscode.commands.registerCommand("mel.restartServer", () => {
      void serverManager
        .restart()
        .then(() => panelProvider.refreshAll())
        .catch((err) => {
          void vscode.window.showErrorMessage(
            `Failed to restart Mel server: ${err instanceof Error ? err.message : String(err)}`,
          );
        });
    }),
    vscode.commands.registerCommand("mel.showLogs", () => {
      output.show(true);
    }),
    vscode.commands.registerCommand("mel.setAttachToken", async () => {
      const value = await vscode.window.showInputBox({
        prompt: "Enter the Bearer token for your running `mel --serve` server",
        password: true,
        ignoreFocusOut: true,
      });
      if (value === undefined) return;
      await context.secrets.store(ATTACH_TOKEN_SECRET_KEY, value.trim());
      void vscode.window.showInformationMessage("Saved Mel attach token to SecretStorage.");
      if (vscode.workspace.getConfiguration("mel").get<string>("attachUrl", "").trim()) {
        await serverManager.restart().catch(() => {});
        await panelProvider.refreshAll();
      }
    }),
    vscode.commands.registerCommand("mel.clearAttachToken", async () => {
      await context.secrets.delete(ATTACH_TOKEN_SECRET_KEY);
      void vscode.window.showInformationMessage("Cleared Mel attach token from SecretStorage.");
    }),
    vscode.commands.registerCommand("mel.refreshChanges", () => {
      void changesProvider.refresh();
    }),
    vscode.commands.registerCommand("mel.switchDiffScope", async () => {
      const picked = await vscode.window.showQuickPick(
        [
          { label: "This turn", description: "Changes since the previous turn checkpoint", value: "turn" as DiffScope },
          { label: "Uncommitted", description: "All uncommitted working-tree changes", value: "uncommitted" as DiffScope },
          { label: "Whole branch", description: "Changes against the base branch", value: "branch" as DiffScope },
        ],
        { placeHolder: `Current scope: ${changesProvider.getScope()}` },
      );
      if (picked) {
        changesProvider.setScope(picked.value);
      }
    }),
    vscode.commands.registerCommand("mel.revertLastTurn", async () => {
      if (panelProvider.isReadOnly()) {
        void vscode.window.showWarningMessage("Session is read-only (open in another window).");
        return;
      }
      const session = panelProvider.getActiveSession();
      const cps = changesProvider.getCheckpoints();
      if (!session || cps.length === 0) {
        void vscode.window.showInformationMessage("No checkpoints available to revert.");
        return;
      }
      // Revert to the previous checkpoint (e.g. turn N-1, or turn 0 if only 1 turn ran)
      const targetTurn = Math.max(0, session.turns - 1);
      const exact = cps.find((c) => c.turn === targetTurn) ?? cps[cps.length - 1]!;
      await panelProvider.revertTurn(exact.turn);
    }),
    vscode.commands.registerCommand(
      "mel.revertCheckpoint",
      async (item?: ChangesTreeItem) => {
        if (!item || item.kind !== "checkpoint") return;
        await panelProvider.revertTurn(item.checkpoint.turn);
      },
    ),
    vscode.commands.registerCommand(
      "mel.openChangedFileDiff",
      async (item?: ChangesTreeItem) => {
        if (!item || item.kind !== "file") return;
        await changesProvider.openChangedFileDiff(item);
      },
    ),
    vscode.commands.registerCommand("mel.openApprovalDiff", async (callId?: string) => {
      if (typeof callId === "string" && callId) {
        await panelProvider.openApprovalDiff(callId);
      }
    }),
    vscode.workspace.onDidChangeConfiguration((ev) => {
      if (
        ev.affectsConfiguration("mel.executablePath") ||
        ev.affectsConfiguration("mel.attachUrl") ||
        ev.affectsConfiguration("mel.attachToken") ||
        ev.affectsConfiguration("mel.extraArgs") ||
        ev.affectsConfiguration("mel.allowApiAutoApprove")
      ) {
        void serverManager.restart().then(() => panelProvider.refreshAll()).catch(() => {});
      }
    }),
  );
}

export async function deactivate(): Promise<void> {
  const panel = activePanelProvider;
  activePanelProvider = null;
  if (panel) {
    await panel.dispose();
  }
  const mgr = activeServerManager;
  activeServerManager = null;
  if (mgr) {
    await mgr.stop();
  }
}

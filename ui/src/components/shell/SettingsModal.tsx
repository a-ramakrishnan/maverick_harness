import { KeyRound } from "lucide-react";
import { useEffect, useState } from "react";
import { toast } from "sonner";

import * as api from "@/api/client";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { useHarnessStore } from "@/store/harness-store";

interface SettingsModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function SettingsModal({ open, onOpenChange }: SettingsModalProps) {
  const store = useHarnessStore();
  const [settings, setSettings] = useState<api.ProviderSettings | null>(null);
  const [openaiKey, setOpenaiKey] = useState("");
  const [anthropicKey, setAnthropicKey] = useState("");
  const [openrouterKey, setOpenrouterKey] = useState("");
  const [ollamaUrl, setOllamaUrl] = useState("");
  const [saveToEnv, setSaveToEnv] = useState(false);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    let active = true;
    void api
      .getProviderSettings()
      .then((res) => {
        if (!active) return;
        setSettings(res);
        setOllamaUrl(res.ollama.base_url);
      })
      .catch(() => {
        if (active) setSettings(null);
      });
    return () => {
      active = false;
    };
  }, [open]);

  const handleSave = async () => {
    setSaving(true);
    try {
      const payload: api.ProviderSettingsUpdate = { save_to_env: saveToEnv };
      if (openaiKey.trim()) payload.openai_api_key = openaiKey.trim();
      if (anthropicKey.trim()) payload.anthropic_api_key = anthropicKey.trim();
      if (openrouterKey.trim()) payload.openrouter_api_key = openrouterKey.trim();
      if (ollamaUrl.trim() && ollamaUrl.trim() !== settings?.ollama.base_url) {
        payload.ollama_base_url = ollamaUrl.trim();
      }
      const updated = await api.updateProviderSettings(payload);
      setSettings(updated);
      setOpenaiKey("");
      setAnthropicKey("");
      setOpenrouterKey("");
      toast.success(
        saveToEnv
          ? "Provider settings updated & saved to .env"
          : "Provider settings updated for this session",
      );
      void store.refresh();
      onOpenChange(false);
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Failed to update provider settings");
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <KeyRound className="size-4 text-primary" /> Provider Keys &amp; Local Servers
          </DialogTitle>
          <DialogDescription className="text-xs">
            Keys are applied immediately to the local Mel engine and never sent back in plaintext.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3 py-2 text-xs">
          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <label htmlFor="openai-key" className="font-medium">
                OpenAI API Key
              </label>
              <span className="font-mono text-[10px] text-muted-foreground">
                {settings?.openai.configured ? settings.openai.masked_key : "Not set"}
              </span>
            </div>
            <input
              id="openai-key"
              type="password"
              value={openaiKey}
              onChange={(e) => setOpenaiKey(e.target.value)}
              placeholder="sk-..."
              className="h-8 w-full rounded-md border border-border bg-background px-2.5 font-mono text-xs outline-none focus:border-primary"
            />
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <label htmlFor="anthropic-key" className="font-medium">
                Anthropic API Key
              </label>
              <span className="font-mono text-[10px] text-muted-foreground">
                {settings?.anthropic.configured ? settings.anthropic.masked_key : "Not set"}
              </span>
            </div>
            <input
              id="anthropic-key"
              type="password"
              value={anthropicKey}
              onChange={(e) => setAnthropicKey(e.target.value)}
              placeholder="sk-ant-..."
              className="h-8 w-full rounded-md border border-border bg-background px-2.5 font-mono text-xs outline-none focus:border-primary"
            />
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <label htmlFor="openrouter-key" className="font-medium">
                OpenRouter API Key
              </label>
              <span className="font-mono text-[10px] text-muted-foreground">
                {settings?.openrouter.configured ? settings.openrouter.masked_key : "Not set"}
              </span>
            </div>
            <input
              id="openrouter-key"
              type="password"
              value={openrouterKey}
              onChange={(e) => setOpenrouterKey(e.target.value)}
              placeholder="sk-or-..."
              className="h-8 w-full rounded-md border border-border bg-background px-2.5 font-mono text-xs outline-none focus:border-primary"
            />
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <label htmlFor="ollama-url" className="font-medium">
                Local Ollama URL
              </label>
              <span className="font-mono text-[10px] text-muted-foreground">
                {settings?.ollama.detected_models.length
                  ? `${settings.ollama.detected_models.length} model(s)`
                  : "Offline"}
              </span>
            </div>
            <input
              id="ollama-url"
              type="text"
              value={ollamaUrl}
              onChange={(e) => setOllamaUrl(e.target.value)}
              placeholder="http://localhost:11434/v1"
              className="h-8 w-full rounded-md border border-border bg-background px-2.5 font-mono text-xs outline-none focus:border-primary"
            />
          </div>

          {settings?.roles && settings.roles.length > 0 && (
            <div className="space-y-1.5 rounded-md border border-border/70 bg-muted/20 p-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-foreground">Role Routing</span>
                {settings.fallback && settings.fallback.length > 0 && (
                  <span className="font-mono text-[10px] text-muted-foreground">
                    fallback: {settings.fallback.join(", ")}
                  </span>
                )}
              </div>
              <div className="space-y-1">
                {settings.roles.map((r) => (
                  <div
                    key={r.role}
                    className="flex items-baseline justify-between gap-2 font-mono text-[11px]"
                    title={
                      r.skipped.length > 0
                        ? r.skipped.map((s) => `skipped ${s.model_spec}: ${s.reason}`).join("; ")
                        : undefined
                    }
                  >
                    <span className="text-muted-foreground">{r.role}</span>
                    <span className="truncate text-foreground">
                      {r.model_spec || "(none)"}{" "}
                      <span className="text-[10px] text-muted-foreground">({r.source})</span>
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          <label className="flex items-center gap-2 pt-1 text-xs text-muted-foreground">
            <input
              type="checkbox"
              checked={saveToEnv}
              onChange={(e) => setSaveToEnv(e.target.checked)}
              className="rounded border-border"
            />
            Also save changes to <code className="font-mono text-[11px]">~/.maverick/.env</code>{" "}
            (mode 0600)
          </label>
        </div>

        <DialogFooter>
          <Button variant="ghost" size="sm" type="button" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button size="sm" type="button" disabled={saving} onClick={() => void handleSave()}>
            {saving ? "Saving..." : "Save"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

import { useCallback, useEffect, useState } from "react";
import { BellRing, CheckCircle2, Save, Send, XCircle } from "lucide-react";

interface AlertsFormState {
  enabled: boolean;
  ntfyEnabled: boolean;
  ntfyServer: string;
  ntfyTopic: string;
  telegramEnabled: boolean;
  telegramBotToken: string;
  telegramBotTokenSet: boolean;
  telegramChatId: string;
  webhookEnabled: boolean;
  webhookUrl: string;
  webhookUrlSet: boolean;
}

export function TradeAlertsPage({ gatewayBaseUrl }: { gatewayBaseUrl: string }) {
  const apiBase = gatewayBaseUrl.replace(/\/+$/, "");
  const [form, setForm] = useState<AlertsFormState>({
    enabled: false,
    ntfyEnabled: true,
    ntfyServer: "https://ntfy.sh",
    ntfyTopic: "",
    telegramEnabled: false,
    telegramBotToken: "",
    telegramBotTokenSet: false,
    telegramChatId: "",
    webhookEnabled: false,
    webhookUrl: "",
    webhookUrlSet: false,
  });
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null);

  const loadConfig = useCallback(async () => {
    try {
      const res = await fetch(`${apiBase}/api/review/alerts/config`);
      const json = await res.json();
      if (json?.ok && json?.data) {
        const d = json.data;
        setForm((prev) => ({
          ...prev,
          enabled: Boolean(d.enabled),
          ntfyEnabled: Boolean(d.ntfyEnabled),
          ntfyServer: String(d.ntfyServer || "https://ntfy.sh"),
          ntfyTopic: String(d.ntfyTopic || ""),
          telegramEnabled: Boolean(d.telegramEnabled),
          telegramBotToken: "",
          telegramBotTokenSet: Boolean(d.telegramBotTokenSet),
          telegramChatId: String(d.telegramChatId || ""),
          webhookEnabled: Boolean(d.webhookEnabled),
          webhookUrl: "",
          webhookUrlSet: Boolean(d.webhookUrlSet),
        }));
      }
    } catch {
      // ignore
    }
  }, [apiBase]);

  useEffect(() => {
    void loadConfig();
  }, [loadConfig]);

  const handleSave = async () => {
    setSaving(true);
    setStatus(null);
    try {
      const payload: Record<string, unknown> = {
        enabled: form.enabled,
        ntfyEnabled: form.ntfyEnabled,
        ntfyServer: form.ntfyServer.trim() || "https://ntfy.sh",
        ntfyTopic: form.ntfyTopic.trim(),
        telegramEnabled: form.telegramEnabled,
        telegramChatId: form.telegramChatId.trim(),
        webhookEnabled: form.webhookEnabled,
      };
      if (form.telegramBotToken.trim()) {
        payload.telegramBotToken = form.telegramBotToken.trim();
      }
      if (form.webhookUrl.trim()) {
        payload.webhookUrl = form.webhookUrl.trim();
      }
      const res = await fetch(`${apiBase}/api/review/alerts/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = await res.json();
      if (json?.ok) {
        setStatus({ ok: true, text: "Trade alert settings saved." });
        await loadConfig();
      } else {
        setStatus({ ok: false, text: json?.error?.message || "Failed to save settings." });
      }
    } catch {
      setStatus({ ok: false, text: "Network error saving alert settings." });
    } finally {
      setSaving(false);
    }
  };

  const handleTest = async () => {
    setTesting(true);
    setStatus(null);
    try {
      const res = await fetch(`${apiBase}/api/review/alerts/test`, { method: "POST" });
      const json = await res.json();
      if (json?.ok) {
        const deliveries: Array<{ channel: string; ok: boolean; error?: string }> =
          json?.data?.deliveries ?? [];
        const okList = deliveries.filter((d) => d.ok).map((d) => d.channel);
        const failList = deliveries
          .filter((d) => !d.ok)
          .map((d) => `${d.channel}: ${d.error || "failed"}`);
        if (okList.length > 0 && failList.length === 0) {
          setStatus({ ok: true, text: `Test notification delivered via ${okList.join(", ")}.` });
        } else {
          setStatus({
            ok: okList.length > 0,
            text: [
              okList.length ? `Delivered: ${okList.join(", ")}` : "",
              failList.length ? `Failed: ${failList.join(" | ")}` : "No enabled channels configured.",
            ]
              .filter(Boolean)
              .join(" — "),
          });
        }
      } else {
        setStatus({ ok: false, text: json?.error?.message || "Test alert failed." });
      }
    } catch {
      setStatus({ ok: false, text: "Network error sending test alert." });
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <div className="flex items-center gap-2.5">
          <BellRing className="w-5 h-5 text-[#10B981]" />
          <h1 className="text-xl font-semibold tracking-tight text-white">Trade Alerts</h1>
        </div>
        <p className="text-xs text-[#8B95A5] mt-1">
          Trade-only phone notifications: you will ONLY be alerted when the 6-System Rule Engine executes a real demo trade on{" "}
          <strong className="text-white">XAU/USD</strong> or <strong className="text-white">EUR/USD</strong>.
        </p>
      </div>

      {status ? (
        <div
          className={`px-4 py-3 rounded-xl border text-xs flex items-center gap-2.5 ${
            status.ok
              ? "bg-[#10B981]/10 border-[#10B981]/30 text-[#10B981]"
              : "bg-rose-500/10 border-rose-500/30 text-rose-300"
          }`}
        >
          {status.ok ? (
            <CheckCircle2 className="w-4 h-4 shrink-0" />
          ) : (
            <XCircle className="w-4 h-4 shrink-0" />
          )}
          <span>{status.text}</span>
        </div>
      ) : null}

      <div className="rounded-2xl bg-[#0F1422] border border-white/[0.07] p-6 space-y-6">
        {/* Master Enable Toggle */}
        <label className="flex items-center justify-between gap-4 cursor-pointer">
          <div>
            <div className="text-sm font-semibold text-white">Enable Trade Execution Alerts</div>
            <div className="text-xs text-[#8B95A5]">
              Push a phone alert immediately when OANDA fills a trade or places a 4h pullback limit order.
            </div>
          </div>
          <input
            type="checkbox"
            checked={form.enabled}
            onChange={(e) => setForm((f) => ({ ...f, enabled: e.target.checked }))}
            className="w-5 h-5 accent-[#10B981]"
          />
        </label>

        {/* ntfy.sh */}
        <div className="pt-5 border-t border-white/[0.06] space-y-3">
          <label className="flex items-center gap-2.5 cursor-pointer">
            <input
              type="checkbox"
              checked={form.ntfyEnabled}
              onChange={(e) => setForm((f) => ({ ...f, ntfyEnabled: e.target.checked }))}
              className="w-4 h-4 accent-[#10B981]"
            />
            <span className="text-sm font-semibold text-white">ntfy.sh (Easiest — iOS & Android)</span>
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] text-[#8B95A5] mb-1">Server URL</label>
              <input
                type="text"
                value={form.ntfyServer}
                onChange={(e) => setForm((f) => ({ ...f, ntfyServer: e.target.value }))}
                placeholder="https://ntfy.sh"
                className="w-full px-3 py-2 rounded-lg bg-[#090D16] border border-white/[0.08] text-xs text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#8B95A5] mb-1">Your Private Topic Name</label>
              <input
                type="text"
                value={form.ntfyTopic}
                onChange={(e) => setForm((f) => ({ ...f, ntfyTopic: e.target.value }))}
                placeholder="e.g. gold-eu-trades-9821"
                className="w-full px-3 py-2 rounded-lg bg-[#090D16] border border-white/[0.08] text-xs text-white font-mono"
              />
            </div>
          </div>
        </div>

        {/* Telegram */}
        <div className="pt-5 border-t border-white/[0.06] space-y-3">
          <label className="flex items-center gap-2.5 cursor-pointer">
            <input
              type="checkbox"
              checked={form.telegramEnabled}
              onChange={(e) => setForm((f) => ({ ...f, telegramEnabled: e.target.checked }))}
              className="w-4 h-4 accent-[#10B981]"
            />
            <span className="text-sm font-semibold text-white">Telegram Bot</span>
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] text-[#8B95A5] mb-1">
                Bot Token {form.telegramBotTokenSet ? "(Saved — leave blank to keep)" : ""}
              </label>
              <input
                type="password"
                value={form.telegramBotToken}
                onChange={(e) => setForm((f) => ({ ...f, telegramBotToken: e.target.value }))}
                placeholder="123456789:ABC..."
                className="w-full px-3 py-2 rounded-lg bg-[#090D16] border border-white/[0.08] text-xs text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#8B95A5] mb-1">Chat ID</label>
              <input
                type="text"
                value={form.telegramChatId}
                onChange={(e) => setForm((f) => ({ ...f, telegramChatId: e.target.value }))}
                placeholder="e.g. 987654321"
                className="w-full px-3 py-2 rounded-lg bg-[#090D16] border border-white/[0.08] text-xs text-white font-mono"
              />
            </div>
          </div>
        </div>

        {/* Discord / Webhook */}
        <div className="pt-5 border-t border-white/[0.06] space-y-3">
          <label className="flex items-center gap-2.5 cursor-pointer">
            <input
              type="checkbox"
              checked={form.webhookEnabled}
              onChange={(e) => setForm((f) => ({ ...f, webhookEnabled: e.target.checked }))}
              className="w-4 h-4 accent-[#10B981]"
            />
            <span className="text-sm font-semibold text-white">Discord / Custom Webhook</span>
          </label>
          <div>
            <label className="block text-[11px] text-[#8B95A5] mb-1">
              Webhook URL {form.webhookUrlSet ? "(Saved — leave blank to keep)" : ""}
            </label>
            <input
              type="password"
              value={form.webhookUrl}
              onChange={(e) => setForm((f) => ({ ...f, webhookUrl: e.target.value }))}
              placeholder="https://discord.com/api/webhooks/..."
              className="w-full px-3 py-2 rounded-lg bg-[#090D16] border border-white/[0.08] text-xs text-white font-mono"
            />
          </div>
        </div>

        {/* Action Buttons */}
        <div className="pt-4 border-t border-white/[0.06] flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={saving}
            onClick={() => void handleSave()}
            className="px-4 py-2 rounded-xl bg-[#10B981] text-[#090D16] text-xs font-semibold hover:bg-[#059669] flex items-center gap-2 cursor-pointer disabled:opacity-50"
          >
            <Save className="w-3.5 h-3.5" />
            {saving ? "Saving..." : "Save Settings"}
          </button>
          <button
            type="button"
            disabled={testing}
            onClick={() => void handleTest()}
            className="px-4 py-2 rounded-xl bg-white/[0.07] text-white text-xs font-semibold hover:bg-white/[0.12] flex items-center gap-2 cursor-pointer disabled:opacity-50"
          >
            <Send className="w-3.5 h-3.5" />
            {testing ? "Sending..." : "Send Test Alert"}
          </button>
        </div>
      </div>
    </div>
  );
}

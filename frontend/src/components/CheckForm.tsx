import { useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";
import type { Submission } from "@/api/client";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { EXAMPLES } from "@/lib/examples";
import { isWebUrl } from "@/lib/utils";

// Limits from the API contract (schemas.py, pdf.py). The server enforces them; these only warn early.
const MAX_TEXT = 20_000;
const MAX_PDF_BYTES = 5 * 1024 * 1024;

type Mode = Submission["type"];
const field = "w-full rounded-md border border-border bg-card px-3 py-2 text-sm";

export function CheckForm({ busy, onSubmit, onReset }:
  { busy: boolean; onSubmit: (s: Submission) => void; onReset: () => void }) {
  const { t } = useTranslation();
  const [mode, setMode] = useState<Mode>("text");
  const [text, setText] = useState("");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [problem, setProblem] = useState<"empty" | "badUrl" | "pdfTooBig" | null>(null);

  // A result belongs to what was submitted: drop it when the input changes.
  const changed = () => { setProblem(null); onReset(); };
  const switchMode = (next: string) => {
    setMode(next as Mode);
    setFile(null); // the file input is unmounted, so its choice is gone from the screen
    changed();
  };

  function submit(event: FormEvent) {
    event.preventDefault();
    if (mode === "text") {
      if (!text.trim()) return setProblem("empty");
      onSubmit({ type: "text", text: text.trim() });
    } else if (mode === "url") {
      if (!url.trim()) return setProblem("empty");
      if (!isWebUrl(url.trim())) return setProblem("badUrl");
      onSubmit({ type: "url", url: url.trim() });
    } else {
      if (!file) return setProblem("empty");
      if (file.size > MAX_PDF_BYTES) return setProblem("pdfTooBig");
      onSubmit({ type: "pdf", file });
    }
    setProblem(null);
  }

  return (
    <form onSubmit={submit} noValidate>
      <p className="mb-2 text-sm font-medium" id="what">{t("form.what")}</p>
      <Tabs value={mode} onValueChange={switchMode}>
        <TabsList aria-labelledby="what">
          {(["text", "url", "pdf"] as const).map((m) => (
            <TabsTrigger key={m} value={m} disabled={busy}>{t(`form.mode.${m}`)}</TabsTrigger>
          ))}
        </TabsList>
        <TabsContent value="text" className="mt-3">
          <label htmlFor="text" className="mb-1 block text-sm">{t("form.textLabel")}</label>
          <textarea id="text" dir="auto" rows={7} maxLength={MAX_TEXT} className={field} value={text}
            disabled={busy} placeholder={t("form.textPlaceholder")}
            onChange={(e) => { setText(e.target.value); changed(); }} />
          <p className="text-right text-xs text-muted-foreground">{text.length} / {MAX_TEXT}</p>
          <div className="flex flex-wrap items-center gap-3 text-sm text-muted-foreground">
            <span>{t("form.examples")}</span>
            {EXAMPLES.map((ex) => (
              <Button key={ex.lang} type="button" variant="link" size="inline" disabled={busy}
                onClick={() => { setText(ex.text); changed(); }}>
                {t(`form.example.${ex.lang}`)}
              </Button>
            ))}
          </div>
        </TabsContent>
        <TabsContent value="url" className="mt-3">
          <label htmlFor="url" className="mb-1 block text-sm">{t("form.urlLabel")}</label>
          <input id="url" type="url" maxLength={2048} className={field} value={url} disabled={busy}
            placeholder="https://" onChange={(e) => { setUrl(e.target.value); changed(); }} />
        </TabsContent>
        <TabsContent value="pdf" className="mt-3">
          <label htmlFor="pdf" className="mb-1 block text-sm">{t("form.pdfLabel")}</label>
          <input id="pdf" type="file" accept="application/pdf,.pdf" className={field} disabled={busy}
            onChange={(e) => { setFile(e.target.files?.[0] ?? null); changed(); }} />
        </TabsContent>
      </Tabs>
      {problem && <p role="alert" className="mt-2 text-sm text-danger">{t(`form.${problem}`)}</p>}
      <Button type="submit" className="mt-3" disabled={busy}>{t("form.submit")}</Button>
    </form>
  );
}

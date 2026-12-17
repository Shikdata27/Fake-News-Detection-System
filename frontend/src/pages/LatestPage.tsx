import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { latest, type LatestItem } from "@/api/client";
import { ErrorAlert } from "@/components/ErrorAlert";
import { EvidenceCard } from "@/components/EvidenceCard";
import { Badge, type Tone } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { isWebUrl } from "@/lib/utils";

const TONE: Record<LatestItem["result"]["verdict"], Tone> =
  { rated_false: "danger", rated_true: "success", ratings_conflict: "warning", none: "neutral" };

function Article({ item }: { item: LatestItem }) {
  const { t, i18n } = useTranslation();
  const { verdict, reason, evidence } = item.result;
  const when = new Date(item.checked_at).toLocaleString(i18n.language, { dateStyle: "medium", timeStyle: "short" });
  return (
    <Card role="article">
      <p className="font-medium" dir="auto">
        {isWebUrl(item.url)
          ? <a className="hover:underline" href={item.url} target="_blank" rel="noopener noreferrer">{item.title || item.url}</a>
          : item.title}
      </p>
      <p className="mt-1 text-xs text-muted-foreground">
        {[item.source, item.published_on, t("latest.checked", { when })].filter(Boolean).join(" · ")}
      </p>
      <div className="mt-2">
        <Badge tone={TONE[verdict]}>
          {verdict === "none" ? t(`reason.${reason}`) : t(`latest.verdict.${verdict}`)}
        </Badge>
      </div>
      {verdict === "none" && <p className="mt-1 text-xs text-muted-foreground">{t("latest.none")}</p>}
      {evidence.length > 0 && (
        <details className="mt-2 text-sm">
          <summary className="cursor-pointer">{t("latest.details", { count: evidence.length })}</summary>
          <div className="mt-2 space-y-2">
            {evidence.map((e, i) => <EvidenceCard key={`${e.id}-${i}`} evidence={e} />)}
          </div>
        </details>
      )}
    </Card>
  );
}

export function LatestPage() {
  const { t } = useTranslation();
  const query = useQuery({ queryKey: ["latest"], queryFn: ({ signal }) => latest(signal), retry: 1 });
  return (
    <section className="space-y-3">
      <h2 className="font-semibold">{t("latest.title")}</h2>
      <p className="text-sm text-muted-foreground">{t("latest.note")}</p>
      {query.isPending && <p className="text-sm">{t("latest.loading")}</p>}
      {query.isError && <ErrorAlert error={query.error} />}
      {query.data?.length === 0 && <p className="text-sm">{t("latest.empty")}</p>}
      {query.data?.map((item) => <Article key={item.url} item={item} />)}
    </section>
  );
}

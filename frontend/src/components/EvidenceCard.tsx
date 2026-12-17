import { ExternalLink } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { Evidence } from "@/api/client";
import { Badge, type Tone } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { isWebUrl } from "@/lib/utils";

const RATING_TONE: Record<Evidence["fact_check"]["rating_class"], Tone> =
  { false: "danger", true: "success", mixed: "warning", unrated: "neutral" };

/** Everything in `fact_check` is third-party text: it is only ever rendered as text. */
export function EvidenceCard({ evidence }: { evidence: Evidence }) {
  const { t } = useTranslation();
  const { fact_check: fc, match } = evidence;
  const same = match === "same_wording";
  const rating = fc.rating ?? t(`ratingClass.${fc.rating_class}`);

  return (
    <Card role="article">
      <p className="font-medium" lang={fc.language} dir="auto">{fc.claim}</p>
      <div className="mt-2 flex flex-wrap gap-2">
        <Badge tone={same ? "info" : "neutral"}>{t(`match.${match}`)}</Badge>
        {/* The rating belongs to the checked claim: colour it only if that claim is yours. */}
        <Badge tone={same ? RATING_TONE[fc.rating_class] : "neutral"} className="max-w-full break-words">
          {t("result.rated", { rating })}
        </Badge>
      </div>
      {evidence.matched_text && (
        <p className="mt-2 text-sm" dir="auto">{t("result.matched")}: “{evidence.matched_text}”</p>
      )}
      <p className="mt-2 text-xs text-muted-foreground">
        {[fc.publisher, fc.published_on,
          t("result.similarity", { value: evidence.model_scores.similarity.toFixed(2) })]
          .filter(Boolean).join(" · ")}
      </p>
      {isWebUrl(fc.url) && (
        <Button asChild variant="link" size="inline" className="mt-2">
          <a href={fc.url} target="_blank" rel="noopener noreferrer">
            {t("result.read")}<ExternalLink aria-hidden size={14} />
          </a>
        </Button>
      )}
    </Card>
  );
}

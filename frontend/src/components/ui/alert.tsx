import type { ComponentProps, ReactNode } from "react";
import { cn } from "@/lib/utils";
import type { Tone } from "./badge";

const tones: Record<Tone, string> = {
  neutral: "border-border bg-muted",
  info: "border-info/40 bg-info/10",
  danger: "border-danger/40 bg-danger/10",
  success: "border-success/40 bg-success/10",
  warning: "border-warning/40 bg-warning/10",
};

export function Alert({ tone = "neutral", title, icon, className, children, ...props }:
  Omit<ComponentProps<"div">, "title"> & { tone?: Tone; title: ReactNode; icon?: ReactNode }) {
  return (
    <div className={cn("flex gap-3 rounded-lg border p-4", tones[tone], className)} {...props}>
      {icon && <span aria-hidden className="mt-0.5 shrink-0">{icon}</span>}
      <div>
        <h2 className="font-semibold">{title}</h2>
        {children && <div className="mt-1 text-sm">{children}</div>}
      </div>
    </div>
  );
}

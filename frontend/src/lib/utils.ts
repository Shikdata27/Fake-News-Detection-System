import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export const cn = (...inputs: ClassValue[]) => twMerge(clsx(inputs));

/** Third-party URLs are only linked when they are plain web addresses. */
export const isWebUrl = (url: string | null): url is string => !!url && /^https?:\/\//i.test(url);

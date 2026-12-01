import type { Metadata, Viewport } from "next";
import "./globals.css";
export const metadata: Metadata = { title: "Urdu emotional speech recorder", description: "Record Urdu sentences in different emotions for our course TTS project." };
export const viewport: Viewport = { width: "device-width", initialScale: 1 };
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (<html lang="en"><body>{children}</body></html>);
}

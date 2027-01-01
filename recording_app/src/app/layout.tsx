import type { Metadata, Viewport } from "next";
import { Noto_Nastaliq_Urdu } from "next/font/google";
import "./globals.css";
const nastaliq = Noto_Nastaliq_Urdu({ subsets: ["arabic"], weight: ["400"], display: "swap", variable: "--nastaliq" });
export const metadata: Metadata = { title: "Urdu voice recording", description: "Record Urdu conversations for our course text-to-speech project." };
export const viewport: Viewport = { width: "device-width", initialScale: 1 };
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (<html lang="en" className={nastaliq.variable}><body>{children}</body></html>);
}

import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Credit Decision Simulator | PM Policy Lab",
  description:
    "Interactive credit underwriting policy simulator balancing growth, default risk, explainability, and fairness.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col selection:bg-emerald-200 selection:text-emerald-950">
        {children}
      </body>
    </html>
  );
}

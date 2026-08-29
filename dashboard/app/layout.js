import "./globals.css";

export const metadata = {
  title: "Fraud Risk Manager",
  description:
    "Detector + verifier + auto-responder with a bounded, explainable, auditable decision per transaction.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

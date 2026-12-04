import type { MetadataRoute } from "next";

// Lets phones "Add to Home Screen" with the PlantCare icon.
export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "PlantCare AI",
    short_name: "PlantCare",
    description: "Barg rasmidan oʻsimlik kasalligini aniqlash · Plant leaf disease check",
    start_url: "/",
    display: "standalone",
    background_color: "#fafafa",
    theme_color: "#15803d",
    icons: [
      { src: "/icon-192.png", sizes: "192x192", type: "image/png" },
      { src: "/icon-512.png", sizes: "512x512", type: "image/png" },
    ],
  };
}

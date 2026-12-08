# Researcher Portfolio — GitHub Pages

A responsive bilingual (Chinese/English) static research homepage with a CesiumJS globe demo and a reserved Potree point-cloud integration page.

## 1. Included features

- Responsive modern dark/blue technology-style layout
- Chinese / English language switch (preference saved in browser local storage)
- About, research interests, publications, projects, notes and contact sections
- CesiumJS interactive globe with OpenStreetMap imagery, Tokyo fly-to and sample marker
- Potree integration placeholder and point-cloud deployment instructions
- Sample GeoJSON data

## 2. Quick deploy to GitHub Pages

1. Create a **public** repository named exactly `YOUR-GITHUB-USERNAME.github.io`.
2. Upload all files and folders in this package to the repository root. Keep `index.html` at the root.
3. In the repository, open **Settings → Pages**.
4. Under **Build and deployment**, choose **Deploy from a branch**.
5. Select branch `main` and folder `/(root)`, then save.
6. Wait for the deployment to finish. Visit `https://YOUR-GITHUB-USERNAME.github.io/`.

For a project site instead of a user site, use any repository name and the URL will be `https://YOUR-GITHUB-USERNAME.github.io/REPOSITORY-NAME/`. In that case, update relative paths only if you move files outside this package's structure; the current links are relative and work from a project subpath too.

## 3. Personalize the site

Edit `index.html` and `assets/js/i18n.js`:

- Replace `研究者姓名` / `Researcher Name`
- Replace position, affiliation and biography
- Replace the sample publications, author names, journal names, DOI/PDF links
- Replace sample project descriptions and GitHub links
- Replace `your-email@example.com` with your public contact email
- Replace generic GitHub, Google Scholar and ORCID links
- Add your portrait to `assets/images/` if desired, then replace the avatar placeholder in `index.html`

Text that changes with the language switch is stored in `assets/js/i18n.js`. Keep the matching `data-i18n` keys in the HTML.

## 4. CesiumJS globe

The 3D lab is at `3d/index.html`. It loads CesiumJS 1.123 from the Cesium CDN and uses public OpenStreetMap raster tiles for the demo globe. No Cesium ion token is required for this basic demo.

To load your own GeoJSON, uncomment and edit this line in `3d/index.html`:

```js
Cesium.GeoJsonDataSource.load('../data/sample-sites.geojson')
  .then(ds => viewer.dataSources.add(ds));
```

To load a 3D Tiles tileset, use an HTTPS URL to a hosted `tileset.json`:

```js
const tileset = await Cesium.Cesium3DTileset.fromUrl('https://YOUR-HOST/tileset.json');
viewer.scene.primitives.add(tileset);
```

For Cesium World Terrain or Cesium ion-hosted assets, create your own Cesium ion access token and configure it according to the current CesiumJS documentation. Do not commit a private or unrestricted token to a public repository.

## 5. Add real LiDAR point clouds with Potree

The Potree tab is intentionally a clearly labelled integration placeholder: a functioning Potree viewer requires the Potree viewer build assets plus data converted into Potree's format. GitHub Pages can serve those static files, but it cannot convert LAS/LAZ files or run a point-cloud processing backend.

Recommended workflow:

1. Convert LAS/LAZ data locally with **PotreeConverter** (choose a converter version compatible with the Potree viewer build you use).
2. The converted output should include `cloud.js` and hierarchy/octree data files.
3. Put the converted output in `3d/pointcloud/` or host it on object storage / a static data host.
4. Add the matching Potree viewer build files (including its required `libs` and `build` assets) to the site, or reference a trusted compatible hosted build.
5. Replace the placeholder inside `#pointViewer` with the Potree viewer container and initialize the viewer with the path to `cloud.js`. Follow the initialization API for the exact Potree version you installed.
6. Test with a small sample cloud first. Large point-cloud folders can be very large and may exceed practical Git repository limits; use external object storage or a dedicated server for large datasets.

Useful projects:
- Potree: https://github.com/potree/potree
- PotreeConverter: https://github.com/potree/PotreeConverter
- CesiumJS: https://github.com/CesiumGS/cesium
- CesiumJS documentation: https://cesium.com/learn/cesiumjs/ref-doc/

**Important:** This starter package includes a working Cesium globe and the Potree integration slot, not a converted sample LiDAR dataset or a bundled Potree distribution. This avoids shipping a huge, version-sensitive third-party build or pretending an empty point-cloud URL is a working dataset.

## 6. Local preview

Because this is a static site, you can preview it with a local static server. From this directory run:

```bash
python -m http.server 8000
```

Then open:
- Homepage: http://localhost:8000/
- 3D lab: http://localhost:8000/3d/

Opening files directly with `file://` may cause browser restrictions for some data requests, so use a local server.

## 7. Custom domain (optional)

In **Settings → Pages → Custom domain**, enter your domain and configure the DNS records at your domain provider. Enable HTTPS when GitHub Pages offers it. See GitHub's official documentation:
https://docs.github.com/en/pages/configuring-a-custom-domain-for-your-github-pages-site

## 8. Limitations

- GitHub Pages hosts static content only. It does not run Python, PHP, Node server processes, databases or user authentication.
- External CDN libraries and map tiles require internet access and may be unavailable on some networks.
- Public OSM tiles are subject to the OpenStreetMap tile usage policy; for production traffic, use a suitable tile provider or host your own tiles.
- This starter is a template. Replace all sample content and links before publishing.


## FAST-LIO2 SLAM Motion Viewer

The site now includes an offline SLAM playback page at `slam-viewer/`. Start with the bundled synthetic demo, then follow [`tools/README_SLAM_VIEWER.md`](tools/README_SLAM_VIEWER.md) to export `/Odometry` and `/cloud_registered` from a ROS1 Noetic bag and publish your own replay dataset.

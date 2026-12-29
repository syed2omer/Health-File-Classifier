(function () {
  var originalClassify = window.classify;
  var originalAddFile = window.addFile;
  var originalLoadSavedDocuments = window.loadSavedDocuments;
  if (!originalClassify || !originalAddFile || !originalLoadSavedDocuments) return;

  window.classify = async function (file) {
    // Text documents photographed as images (prescriptions, forms, reports)
    // must be read and classified from their text before the scan CNN is used.
    // The CNN only gets a chance when OCR is sparse or the text model is unsure.
    var result = await originalClassify(file);
    var name = String(file.name || "").toLowerCase();
    var isSupported = /\.(pdf|png|jpe?g|bmp)$/.test(name);
    var textLength = String(result.text || "").trim().length;
    var shouldTryVision =
      isSupported &&
      textLength < 180 &&
      (result.category === "unknown" || result.category === "imaging" || textLength < 35);
    if (!shouldTryVision) return result;

    try {
      var form = new FormData();
      form.append("file", file, file.name);
      var response = await fetch("http://127.0.0.1:8081/api/classify-modality", {
        method: "POST",
        body: form
      });
      var prediction = await response.json();
      if (!response.ok || prediction.needsReview || !prediction.modality || prediction.modality === "unknown") {
        return result;
      }
      return Object.assign({}, result, {
        category: "imaging",
        modality: prediction.modality,
        source: "Local CNN: " + prediction.modality
      });
    } catch (error) {
      console.info("Scan CNN was unavailable; keeping the existing classification/manual-review result.", error);
      return result;
    }
  };

  window.addFile = async function (file, type, source, extractedText) {
    var prefix = "Local CNN:";
    var modality = String(source || "").indexOf(prefix) === 0
      ? String(source).slice(prefix.length).trim()
      : "";
    if (!modality) return originalAddFile(file, type, source, extractedText);

    var item = {
      file: file,
      type: type,
      source: "Local CNN",
      modality: modality,
      storageStatus: "Saving..."
    };
    filesByCategory[type].unshift(item);
    recent.unshift(item);
    render();

    var form = new FormData();
    form.append("file", file, file.name);
    form.append("category", type);
    form.append("extractedText", extractedText || "");
    form.append("modality", modality);
    try {
      var response = await fetch("http://127.0.0.1:8081/api/documents", {
        method: "POST",
        body: form
      });
      var data = await response.json();
      if (!response.ok) throw new Error(data.error || "Upload failed");
      item.serverId = data.id;
      item.modality = data.modality || modality;
      item.storageStatus = "Saved · " + item.modality + " scan" +
        (data.textReady ? " · text ready" : " · no readable text");
      toast("Saved to " + categories[type].name + " · " + item.modality);
      render();
      await window.loadSavedDocuments();
    } catch (error) {
      item.storageStatus = "Save failed";
      console.error("Backend save failed:", error);
      toast("Storage unavailable. Start the local backend to save this file.");
      render();
    }
  };

  window.loadSavedDocuments = async function () {
    await originalLoadSavedDocuments();
    try {
      var response = await fetch("http://127.0.0.1:8081/api/documents");
      if (!response.ok) return;
      var documents = await response.json();
      var byId = new Map(documents.map(function (document) {
        return [document.id, document];
      }));
      Object.keys(filesByCategory).forEach(function (key) {
        filesByCategory[key].forEach(function (item) {
          var document = item.serverId ? byId.get(item.serverId) : null;
          if (document && document.modality) {
            item.modality = document.modality;
            item.storageStatus = "Saved · " + document.modality + " scan" +
              (document.hasText ? " · text ready" : " · no readable text");
          }
        });
      });
      render();
    } catch (error) {
      console.info("Could not refresh scan modality labels.", error);
    }
  };

  window.loadSavedDocuments();
})();

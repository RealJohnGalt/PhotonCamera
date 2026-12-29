// JNI bridge for the vendored zxing-cpp reader (third_party/zxing-cpp).
// Decodes one RGBA frame and returns the first valid barcode as
// String[10]: { text, format, tl.x, tl.y, tr.x, tr.y, bl.x, bl.y, br.x, br.y },
// or null when nothing is found. Coordinates are in image pixels (origin
// top-left of the supplied frame, which is already display-oriented).
#include <Barcode.h>
#include <BarcodeFormat.h>
#include <ImageView.h>
#include <ReadBarcode.h>
#include <ReaderOptions.h>

#include <jni.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

jobjectArray makeResult(JNIEnv* env, const ZXing::Barcode& bc) {
    const auto pos = bc.position();
    const std::string fields[10] = {
        bc.text(),
        ZXing::ToString(bc.format()),
        std::to_string(pos.topLeft().x), std::to_string(pos.topLeft().y),
        std::to_string(pos.topRight().x), std::to_string(pos.topRight().y),
        std::to_string(pos.bottomLeft().x), std::to_string(pos.bottomLeft().y),
        std::to_string(pos.bottomRight().x), std::to_string(pos.bottomRight().y),
    };
    jclass stringClass = env->FindClass("java/lang/String");
    jobjectArray out = env->NewObjectArray(10, stringClass, nullptr);
    for (int i = 0; i < 10; i++) {
        jstring s = env->NewStringUTF(fields[i].c_str());
        env->SetObjectArrayElement(out, i, s);
        env->DeleteLocalRef(s);
    }
    return out;
}

} // namespace

extern "C" JNIEXPORT jobjectArray JNICALL
Java_com_particlesdevs_photoncamera_ui_qr_QrDecoder_nativeDecode(JNIEnv* env, jclass, jbyteArray pixels,
                                                                jint width, jint height) {
    if (!pixels || width <= 0 || height <= 0) return nullptr;
    const jsize len = env->GetArrayLength(pixels);
    if (len < width * height * 4) return nullptr;
    std::vector<uint8_t> buf(static_cast<size_t>(len));
    env->GetByteArrayRegion(pixels, 0, len, reinterpret_cast<jbyte*>(buf.data()));

    ZXing::ImageView view(buf.data(), width, height, ZXing::ImageFormat::RGBA);
    ZXing::BarcodeFormats formats;
    formats |= ZXing::BarcodeFormat::QRCode;
    formats |= ZXing::BarcodeFormat::MicroQRCode;
    formats |= ZXing::BarcodeFormat::RMQRCode;
    formats |= ZXing::BarcodeFormat::Aztec;
    formats |= ZXing::BarcodeFormat::DataMatrix;
    formats |= ZXing::BarcodeFormat::PDF417;
    formats |= ZXing::BarcodeFormat::Code128;
    formats |= ZXing::BarcodeFormat::Code39;
    formats |= ZXing::BarcodeFormat::Code93;
    formats |= ZXing::BarcodeFormat::Codabar;
    formats |= ZXing::BarcodeFormat::EAN13;
    formats |= ZXing::BarcodeFormat::EAN8;
    formats |= ZXing::BarcodeFormat::UPCA;
    formats |= ZXing::BarcodeFormat::UPCE;
    formats |= ZXing::BarcodeFormat::ITF;
    ZXing::ReaderOptions options;
    options.setFormats(formats);
    options.setTryHarder(true);
    options.setTryRotate(true);
    options.setMaxNumberOfSymbols(1);

    const auto barcodes = ZXing::ReadBarcodes(view, options);
    for (const auto& bc : barcodes) {
        if (bc.isValid() && !bc.text().empty()) return makeResult(env, bc);
    }
    return nullptr;
}

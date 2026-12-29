package com.particlesdevs.photoncamera.ui.qr;

import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.net.wifi.WifiNetworkSuggestion;
import android.os.Build;
import android.provider.ContactsContract;

import com.particlesdevs.photoncamera.R;

/**
 * Parses decoded barcode text into a typed payload with a primary action
 * (open/connect/save/...). Pure parsing plus intent construction; no UI.
 */
public final class BarcodeActions {

    public enum Kind {
        URL(R.string.qr_kind_url, R.string.qr_open),
        WIFI(R.string.qr_kind_wifi, R.string.qr_connect),
        CONTACT(R.string.qr_kind_contact, R.string.qr_save_contact),
        GEO(R.string.qr_kind_geo, R.string.qr_open),
        PHONE(R.string.qr_kind_phone, R.string.qr_open),
        SMS(R.string.qr_kind_sms, R.string.qr_open),
        EMAIL(R.string.qr_kind_email, R.string.qr_open),
        PRODUCT(R.string.qr_kind_product, R.string.qr_search),
        TEXT(R.string.qr_kind_text, R.string.qr_copy);

        public final int labelRes;
        public final int primaryLabelRes;

        Kind(int labelRes, int primaryLabelRes) {
            this.labelRes = labelRes;
            this.primaryLabelRes = primaryLabelRes;
        }
    }

    public static final class Parsed {
        public final Kind kind;
        public final String raw;
        public final String format;
        // WIFI
        public String ssid;
        public String password;
        public String security;
        // CONTACT
        public String contactName;
        public String contactPhone;
        public String contactEmail;
        // Generic payload (url without scheme fixups, geo value, tel number, ...)
        public String payload;

        Parsed(Kind kind, String raw, String format) {
            this.kind = kind;
            this.raw = raw;
            this.format = format;
        }

        public String displayText() {
            switch (kind) {
                case WIFI:
                    return ssid != null ? ssid : raw;
                case CONTACT:
                    if (contactName != null && !contactName.isEmpty()) return contactName;
                    if (contactPhone != null && !contactPhone.isEmpty()) return contactPhone;
                    if (contactEmail != null && !contactEmail.isEmpty()) return contactEmail;
                    return raw;
                default:
                    return payload != null ? payload : raw;
            }
        }

        /** Primary action intent, or null when the kind needs custom handling (Wi-Fi) or is plain text. */
        public Intent primaryIntent() {
            switch (kind) {
                case URL:
                    return new Intent(Intent.ACTION_VIEW, Uri.parse(payload));
                case CONTACT: {
                    Intent i = new Intent(ContactsContract.Intents.Insert.ACTION);
                    i.setType(ContactsContract.RawContacts.CONTENT_TYPE);
                    if (contactName != null) i.putExtra(ContactsContract.Intents.Insert.NAME, contactName);
                    if (contactPhone != null) i.putExtra(ContactsContract.Intents.Insert.PHONE, contactPhone);
                    if (contactEmail != null) i.putExtra(ContactsContract.Intents.Insert.EMAIL, contactEmail);
                    return i;
                }
                case GEO:
                    return new Intent(Intent.ACTION_VIEW, Uri.parse("geo:0,0?q=" + Uri.encode(payload)));
                case PHONE:
                    return new Intent(Intent.ACTION_DIAL, Uri.parse("tel:" + payload));
                case SMS:
                    return new Intent(Intent.ACTION_SENDTO, Uri.parse(payload));
                case EMAIL:
                    return new Intent(Intent.ACTION_SENDTO, Uri.parse(payload));
                case PRODUCT: {
                    Intent i = new Intent(Intent.ACTION_WEB_SEARCH);
                    i.putExtra(android.app.SearchManager.QUERY, payload);
                    return i;
                }
                default:
                    return null;
            }
        }

        /** Attempts a Wi-Fi connection via network suggestions (API 29+). False when unavailable/refused. */
        public boolean connectWifi(Context ctx) {
            if (kind != Kind.WIFI || ssid == null || Build.VERSION.SDK_INT < 29) return false;
            try {
                WifiNetworkSuggestion.Builder b = new WifiNetworkSuggestion.Builder()
                        .setSsid(ssid);
                String sec = security == null ? "" : security.toUpperCase();
                if (password != null && !password.isEmpty() && !sec.contains("NOPASS")) {
                    b.setWpa2Passphrase(password);
                }
                android.net.wifi.WifiManager wm =
                        (android.net.wifi.WifiManager) ctx.getSystemService(Context.WIFI_SERVICE);
                if (wm == null) return false;
                int status = wm.addNetworkSuggestions(java.util.Collections.singletonList(b.build()));
                return status == android.net.wifi.WifiManager.STATUS_NETWORK_SUGGESTIONS_SUCCESS;
            } catch (Throwable t) {
                return false;
            }
        }
    }

    private BarcodeActions() {
    }

    public static Parsed parse(String text, String format) {
        String raw = text != null ? text.trim() : "";
        String fmt = format != null ? format : "";
        if (raw.isEmpty()) return new Parsed(Kind.TEXT, raw, fmt);

        String lower = raw.toLowerCase(java.util.Locale.ROOT);

        if (lower.startsWith("wifi:")) {
            Parsed p = new Parsed(Kind.WIFI, raw, fmt);
            parseWifiFields(raw.substring(5), p);
            p.payload = raw;
            return p;
        }
        if (lower.startsWith("mecard:") || lower.startsWith("begin:vcard")) {
            Parsed p = new Parsed(Kind.CONTACT, raw, fmt);
            parseContactFields(raw, p);
            p.payload = raw;
            return p;
        }
        if (lower.startsWith("geo:")) {
            Parsed p = new Parsed(Kind.GEO, raw, fmt);
            p.payload = raw.substring(4);
            return p;
        }
        if (lower.startsWith("tel:")) {
            Parsed p = new Parsed(Kind.PHONE, raw, fmt);
            p.payload = raw.substring(4);
            return p;
        }
        if (lower.startsWith("smsto:") || lower.startsWith("sms:")) {
            Parsed p = new Parsed(Kind.SMS, raw, fmt);
            p.payload = lower.startsWith("smsto:") ? "smsto:" + raw.substring(6) : "sms:" + raw.substring(4);
            return p;
        }
        if (lower.startsWith("mailto:")) {
            Parsed p = new Parsed(Kind.EMAIL, raw, fmt);
            p.payload = raw;
            return p;
        }
        if (lower.startsWith("matmsg:")) {
            Parsed p = new Parsed(Kind.EMAIL, raw, fmt);
            String to = fieldValue(raw, "TO");
            p.payload = "mailto:" + (to != null ? to : "");
            return p;
        }
        if (lower.startsWith("http://") || lower.startsWith("https://")) {
            Parsed p = new Parsed(Kind.URL, raw, fmt);
            p.payload = raw;
            return p;
        }
        if (lower.startsWith("www.")) {
            Parsed p = new Parsed(Kind.URL, raw, fmt);
            p.payload = "https://" + raw;
            return p;
        }
        boolean numericProduct = raw.matches("\\d{10,13}")
                && (fmt.startsWith("EAN") || fmt.startsWith("UPC") || fmt.startsWith("ISBN")
                || raw.startsWith("978") || raw.startsWith("979"));
        if (numericProduct) {
            Parsed p = new Parsed(Kind.PRODUCT, raw, fmt);
            p.payload = raw;
            return p;
        }
        Parsed p = new Parsed(Kind.TEXT, raw, fmt);
        p.payload = raw;
        return p;
    }

    /** WIFI:T:WPA;S:ssid;P:pass;H:false; — honours backslash escapes. */
    private static void parseWifiFields(String body, Parsed p) {
        for (String field : splitEscaped(body, ';')) {
            int colon = field.indexOf(':');
            if (colon < 0) continue;
            String key = field.substring(0, colon).trim().toUpperCase(java.util.Locale.ROOT);
            String val = unescape(field.substring(colon + 1).trim());
            switch (key) {
                case "S": p.ssid = val; break;
                case "P": p.password = val; break;
                case "T": p.security = val; break;
                default: break;
            }
        }
    }

    private static void parseContactFields(String raw, Parsed p) {
        boolean vcard = raw.toLowerCase(java.util.Locale.ROOT).startsWith("begin:vcard");
        for (String line : raw.split("[;\\r\\n]+")) {
            String t = line.trim();
            int colon = t.indexOf(':');
            if (colon < 0) continue;
            String key = t.substring(0, colon).trim().toUpperCase(java.util.Locale.ROOT);
            String val = t.substring(colon + 1).trim();
            if (vcard) {
                if (key.startsWith("FN")) p.contactName = val;
                else if (key.startsWith("TEL") && p.contactPhone == null) p.contactPhone = val;
                else if (key.startsWith("EMAIL") && p.contactEmail == null) p.contactEmail = val;
            } else {
                switch (key) {
                    case "N": p.contactName = val.replace(',', ' ').trim(); break;
                    case "TEL": if (p.contactPhone == null) p.contactPhone = val; break;
                    case "EMAIL": if (p.contactEmail == null) p.contactEmail = val; break;
                    default: break;
                }
            }
        }
    }

    private static String fieldValue(String raw, String key) {
        for (String field : raw.split(";")) {
            int colon = field.indexOf(':');
            if (colon > 0 && field.substring(0, colon).trim().equalsIgnoreCase(key)) {
                return field.substring(colon + 1).trim();
            }
        }
        return null;
    }

    private static java.util.List<String> splitEscaped(String body, char sep) {
        java.util.List<String> out = new java.util.ArrayList<>();
        StringBuilder cur = new StringBuilder();
        for (int i = 0; i < body.length(); i++) {
            char c = body.charAt(i);
            if (c == '\\' && i + 1 < body.length()) {
                cur.append(c).append(body.charAt(++i));
            } else if (c == sep) {
                out.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        if (cur.length() > 0) out.add(cur.toString());
        return out;
    }

    private static String unescape(String v) {
        StringBuilder sb = new StringBuilder(v.length());
        for (int i = 0; i < v.length(); i++) {
            char c = v.charAt(i);
            if (c == '\\' && i + 1 < v.length()) sb.append(v.charAt(++i));
            else sb.append(c);
        }
        return sb.toString();
    }
}

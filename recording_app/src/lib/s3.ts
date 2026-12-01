import "server-only";
import { S3Client, PutObjectCommand, GetObjectCommand, HeadObjectCommand, ListObjectsV2Command, CopyObjectCommand } from "@aws-sdk/client-s3";

export class ConfigError extends Error {}

function need(name: string): string {
  const v = process.env[name];
  if (!v) throw new ConfigError(`Server is not configured: ${name} is missing`);
  return v;
}

let client: S3Client | null = null;
export function s3(): S3Client {
  if (!client) {
    client = new S3Client({
      region: process.env.S3_REGION || "auto",
      endpoint: need("S3_ENDPOINT"),
      forcePathStyle: process.env.S3_FORCE_PATH_STYLE === "true",
      credentials: { accessKeyId: need("S3_ACCESS_KEY_ID"), secretAccessKey: need("S3_SECRET_ACCESS_KEY") },
      // Do not add default CRC checksums: some S3-compatible stores reject them. We verify integrity ourselves (sha256 + MD5/ETag).
      requestChecksumCalculation: "WHEN_REQUIRED",
      responseChecksumValidation: "WHEN_REQUIRED",
      maxAttempts: 4,
    });
  }
  return client;
}
export const bucket = () => need("S3_BUCKET");

export async function head(key: string) {
  try {
    const r = await s3().send(new HeadObjectCommand({ Bucket: bucket(), Key: key }));
    return { etag: (r.ETag || "").replace(/"/g, ""), bytes: r.ContentLength ?? 0 };
  } catch (e: any) {
    if (e?.$metadata?.httpStatusCode === 404 || e?.name === "NotFound" || e?.name === "NoSuchKey") return null;
    throw e;
  }
}

export async function putObject(key: string, body: Buffer | string, contentType: string, md5b64?: string) {
  const r = await s3().send(new PutObjectCommand({ Bucket: bucket(), Key: key, Body: body, ContentType: contentType, ...(md5b64 ? { ContentMD5: md5b64 } : {}) }));
  return (r.ETag || "").replace(/"/g, "");
}

export async function getText(key: string): Promise<string | null> {
  try {
    const r = await s3().send(new GetObjectCommand({ Bucket: bucket(), Key: key }));
    return (await r.Body!.transformToString()) as string;
  } catch (e: any) {
    if (e?.$metadata?.httpStatusCode === 404 || e?.name === "NoSuchKey") return null;
    throw e;
  }
}

export async function copy(from: string, to: string) {
  await s3().send(new CopyObjectCommand({ Bucket: bucket(), CopySource: encodeURIComponent(`${bucket()}/${from}`).replace(/%2F/g, "/"), Key: to }));
}

export async function listAll(prefix: string, delimiter?: string) {
  const objects: { key: string; etag: string; bytes: number }[] = [];
  const prefixes: string[] = [];
  let token: string | undefined;
  do {
    const r = await s3().send(new ListObjectsV2Command({ Bucket: bucket(), Prefix: prefix, Delimiter: delimiter, ContinuationToken: token }));
    for (const o of r.Contents || []) objects.push({ key: o.Key!, etag: (o.ETag || "").replace(/"/g, ""), bytes: o.Size ?? 0 });
    for (const p of r.CommonPrefixes || []) prefixes.push(p.Prefix!);
    token = r.IsTruncated ? r.NextContinuationToken : undefined;
  } while (token);
  return { objects, prefixes };
}

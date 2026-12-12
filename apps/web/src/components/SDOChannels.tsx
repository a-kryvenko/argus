'use client';

import { useRef, useState } from 'react';
import * as Dialog from '@radix-ui/react-dialog';
import { LoaderCircle, Play, X } from 'lucide-react';
import observationCatalog from '../../../../packages/clio-contracts/src/clio_contracts/observationcatalog/catalog.json';
import styles from './sdo.module.css';

type ImageAsset = { asset_id: string; urls: Record<string, string> };
type SolarImage = ImageAsset & { channel: string };
const channels = observationCatalog.sdo_channels.filter(channel => channel.browse).map(channel => channel.id);
const small = [128, 256, 512];
const large = [1024, 2048, 4096];
const url = (image: SolarImage, size: number, format: string) => {
  const entity = format === 'jpg' && size === 4096 ? 'jpg.original' : `${format}.${size}`;
  return image.urls[entity];
};

function Picture({ image, full = false, onUnavailable }: { image: SolarImage; full?: boolean; onUnavailable?: () => void }) {
  const [failed, setFailed] = useState(false);
  if (failed) return <span className={styles.missing}>Image unavailable</span>;
  const sizes = full ? large : small;
  const display = full ? '(max-aspect-ratio: 1/1) calc(100vw - 24px), calc(100dvh - 80px)' : '(max-width: 1000px) 96px, 140px';
  const srcSet = (format: string) => sizes.map(size => `${url(image, size, format)} ${size}w`).join(', ');
  return <picture className={styles.picture}>
    <source type="image/webp" srcSet={srcSet('webp')} sizes={display} />
    <img src={url(image, full ? 1024 : 256, 'jpg')} srcSet={srcSet('jpg')} sizes={display}
      width={full ? 4096 : 256} height={full ? 4096 : 256} decoding="async"
      alt={`Sun in SDO AIA ${image.channel} Å`} onError={() => { setFailed(true); onUnavailable?.(); }} />
  </picture>;
}

function Movie({ image }: { image: SolarImage }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const started = useRef(false);
  const [loading, setLoading] = useState(true);
  const [hasPlayed, setHasPlayed] = useState(false);
  const [needsPlay, setNeedsPlay] = useState(false);
  const [videoError, setVideoError] = useState(false);
  const code = image.channel.padStart(4, '0');
  const fail = () => { setVideoError(true); setLoading(false); setNeedsPlay(false); };
  const play = async (video: HTMLVideoElement) => {
    started.current = true;
    setNeedsPlay(false);
    setLoading(true);
    try {
      await video.play();
    } catch (error) {
      if (!video.isConnected || (error instanceof DOMException && error.name === 'AbortError')) return;
      setLoading(false);
      setNeedsPlay(true);
    }
  };
  return <div className={styles.movie} aria-busy={loading}>
    <video ref={videoRef} className={loading && !hasPlayed ? styles.loadingVideo : undefined} controls={!loading || hasPlayed} muted loop playsInline preload="auto" onError={fail}
      onCanPlay={event => { if (!started.current) void play(event.currentTarget); }}
      onPlaying={() => { started.current = true; setHasPlayed(true); setLoading(false); setNeedsPlay(false); }}
      onWaiting={() => setLoading(true)}
      onPause={() => setLoading(false)}
      poster={url(image, 1024, 'jpg')} aria-label={`SDO AIA ${image.channel} Å: latest 48 hours`}>
      <source src={`https://sdo.gsfc.nasa.gov/assets/img/latest/mpeg/latest_1024_${code}.mp4`} type="video/mp4" onError={fail} />
    </video>
    {loading && !hasPlayed && <div className={styles.movieStatus} role="status"><LoaderCircle className={styles.spinner} size={24} aria-hidden="true" />Loading video…</div>}
    {needsPlay && !videoError && <div className={styles.movieStatus}><button className={styles.resume} onClick={() => { if (videoRef.current) void play(videoRef.current); }}><Play size={18} aria-hidden="true" />Play video</button></div>}
    {videoError && <p role="alert">Video unavailable. <a href={`https://sdo.gsfc.nasa.gov/data/latest48.php?q=${code}`} target="_blank" rel="noreferrer">Open on NASA</a></p>}
  </div>;
}

function Viewer({ image }: { image: SolarImage }) {
  const [playing, setPlaying] = useState(false);
  return <>
    <div className={styles.viewerHeader}>
      <div><Dialog.Title>SDO · AIA {image.channel} Å</Dialog.Title>
        <Dialog.Description>NASA / SDO{playing ? ' · Live 48-hour movie from NASA' : ''}</Dialog.Description></div>
      <div className={styles.actions}>
        <button onClick={() => setPlaying(value => !value)}>{playing ? 'Image' : <><Play size={14} aria-hidden="true" />Play 48h</>}</button>
        <Dialog.Close className={styles.close} aria-label="Close SDO viewer"><X size={20} aria-hidden="true" /></Dialog.Close>
      </div>
    </div>
    <div className={styles.viewerBody}>
      {playing ? <Movie image={image} /> : <Picture key={image.asset_id} image={image} full />}
    </div>
  </>;
}

export default function SDOChannels({ assets, onViewerOpenChange }: { assets: Record<string, ImageAsset>; onViewerOpenChange: (open: boolean) => void }) {
  const [selected, setSelected] = useState<SolarImage | null>(null);
  const [unavailable, setUnavailable] = useState<string | null>(null);
  const opener = useRef<HTMLButtonElement | null>(null);
  const images = channels.flatMap(channel => {
    const asset = assets[channel];
    return asset?.urls['jpg.256'] && asset.urls['webp.256'] ? [{ channel, ...asset }] : [];
  });
  if (images.length !== channels.length || images.some(image => image.asset_id === unavailable)) return null;
  return <section className={styles.section} aria-label="SDO AIA">
    <div className={styles.strip} role="group" aria-label="SDO AIA channels">
      {images.map(image => {
        return <button key={image.channel} className={styles.channel} aria-label={`Open AIA ${image.channel} Å`}
          onClick={event => { opener.current = event.currentTarget; setSelected(image); onViewerOpenChange(true); }}>
          <span className={styles.thumbnail}><Picture key={image.asset_id} image={image} onUnavailable={() => setUnavailable(image.asset_id)} />
            <span className={styles.channelName} aria-hidden="true">{image.channel} Å</span>
          </span>
        </button>;
      })}
    </div>
    <Dialog.Root open={selected !== null} onOpenChange={open => { if (!open) setSelected(null); onViewerOpenChange(open); }}>
      <Dialog.Portal><Dialog.Overlay className={styles.overlay} />
        <Dialog.Content className={styles.viewer} onKeyDown={event => {
          if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.currentTarget.querySelector('video')) return;
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
          event.preventDefault();
          const direction = event.key === 'ArrowLeft' ? -1 : 1;
          setSelected(current => {
            if (!current) return current;
            const index = images.findIndex(image => image.channel === current.channel);
            return images[(index + direction + images.length) % images.length];
          });
        }} onCloseAutoFocus={event => {
          event.preventDefault();
          opener.current?.focus();
        }}>
          {selected && <Viewer image={selected} />}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  </section>;
}

// Initialize Reveal.js
Reveal.initialize({
    controls: true,
    progress: true,
    center: true,
    hash: true,
    transition: 'slide',
    slideNumber: true,
    showSlideNumber: 'all',
    
    // Highlight.js for code syntax
    highlight: {
        highlightOnLoad: true,
        beforeHighlight: function(block) {
            block.classList.add('hljs');
        }
    },
    
    // Keyboard navigation
    keyboard: {
        67: function() { Reveal.toggleControls(); }, // C key
        70: function() { Reveal.toggleFullscreen(); } // F key
    },
    
    // Auto-animate
    autoAnimateEasing: 'ease',
    autoAnimateDuration: 0.6,
    autoAnimateUnmatched: true
});

// Add custom functionality
document.addEventListener('reveal-ready', function() {
    console.log('Presentation ready!');
    
    // Add click-to-copy for code blocks
    document.querySelectorAll('pre code').forEach(block => {
        block.addEventListener('click', function() {
            navigator.clipboard.writeText(this.textContent);
            
            // Show feedback
            const original = this.textContent;
            this.textContent = '✅ Copied!';
            setTimeout(() => {
                this.textContent = original;
            }, 1000);
        });
    });
});

// Add slide counter
Reveal.on('slidechanged', event => {
    const currentSlide = event.indexh + 1;
    const totalSlides = Reveal.getTotalSlides();
    console.log(`Slide ${currentSlide} of ${totalSlides}`);
});